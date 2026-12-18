"""Robot-side "task done" trigger (Step 31A). Inputs: the actor observation only (encoders, own camera estimates).

armed      the camera object estimate (pelvis frame) once rose > lift above its first valid height (it was carried)
on plate   fresh (age < age) valid object and plate estimates, object xy within r_on of the plate estimate, object z within
           [z_lo, z_hi] of the plate estimate
withdrawn  the right_grasp site from encoder FK (MJCF chain, output/vla/q30/right_grasp_chain.json) farther than d_out
           from the object estimate
fires      armed and on plate and withdrawn for `hold` consecutive policy steps; latched for the rest of the episode.
No simulator state, success flag, contact, true pose or time of success is read.
Observation layout (deploy_spec): joint_pos 0:17 (encoder - default), objects 50:60 = cube xyz, valid, age, plate xyz,
valid, age.
"""
from pathlib import Path

import torch

CHAIN = Path(__file__).resolve().parents[3] / "output/vla/q30/right_grasp_chain.json"


class DoneTrigger:
  def __init__(self, n, obs_joint_names, default_obs, device, hold=25, d_out=0.10, r_on=0.05, z_lo=-0.02, z_hi=0.10,
               lift=0.04, age=0.3):
    from g1pp import safety as SF
    self.fk = SF.ChainFK(SF.Chain.load(str(CHAIN)), list(obs_joint_names), device)
    self.default = default_obs.to(device).reshape(1, -1)
    self.p = dict(hold=hold, d_out=d_out, r_on=r_on, z_lo=z_lo, z_hi=z_hi, lift=lift, age=age)
    self.z0 = torch.full((n,), float("nan"), device=device)
    self.rise = torch.full((n,), -1.0, device=device)
    self.run = torch.zeros(n, dtype=torch.long, device=device)
    self.fired = torch.zeros(n, dtype=torch.bool, device=device)
    self.fire_step = torch.full((n,), -1, dtype=torch.long, device=device)

  def update(self, obs, step):
    """obs [n, 63] actor observation of this policy step -> mask of environments that fire at this step."""
    p = self.p
    ob, ov, oa = obs[:, 50:53], obs[:, 53] > 0.5, obs[:, 54]
    pl, pv, pa = obs[:, 55:58], obs[:, 58] > 0.5, obs[:, 59]
    self.z0 = torch.where(ov & torch.isnan(self.z0), ob[:, 2], self.z0)
    self.rise = torch.where(ov & ~torch.isnan(self.z0), torch.maximum(self.rise, ob[:, 2] - self.z0), self.rise)
    armed = self.rise > p["lift"]
    fresh = ov & pv & (oa < p["age"]) & (pa < p["age"])
    dz = ob[:, 2] - pl[:, 2]
    on = fresh & (torch.norm(ob[:, :2] - pl[:, :2], dim=-1) < p["r_on"]) & (dz > p["z_lo"]) & (dz < p["z_hi"])
    site = self.fk(obs[:, :17] + self.default)["site"]
    out = torch.norm(site - ob, dim=-1) > p["d_out"]
    ok = armed & on & out
    self.run = torch.where(ok, self.run + 1, torch.zeros_like(self.run))
    new = (self.run >= p["hold"]) & ~self.fired
    self.fired |= new
    self.fire_step = torch.where(new, torch.full_like(self.fire_step, step), self.fire_step)
    return new
