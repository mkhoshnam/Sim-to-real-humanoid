"""Grasp and placement quality of a policy in MuJoCo (diagnostic; uses simulator state, never the actor).

Reports
  * grasp: where the cube sits in the hand while carried (cube centre in the right_grasp site frame, i.e. the
    wrist_yaw_link axes), its spread, and how far that is from the site;
  * placement: at the end of each episode, the cube's offset from the plate centre and its tilt; how many successes
    sit close to the plate edge (d_xy > 4 cm: the cube overhangs or is near it).

  uv run python scripts/dev/check_grasp_place.py --run <run> --checkpoint model_N.pt [--num_envs 128]
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_apply

from g1pp.tasks.pick_place.env_cfg import make_env_cfg
from g1pp.tasks.pick_place.mdp import quantities
from g1pp.tasks.pick_place.rl_cfg import ppo_runner_cfg

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--num_envs", type=int, default=128)
a = ap.parse_args()

cfg = make_env_cfg(num_envs=a.num_envs)
cfg.events.pop("push")
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)
runner = MjlabOnPolicyRunner(venv, asdict(ppo_runner_cfg()), device="cuda:0")
runner.load(str(Path(a.run) / a.checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

robot, cube = env.scene["robot"], env.scene["cube"]
wrist = robot.find_bodies(("right_wrist_yaw_link",))[0][0]
N, T = env.num_envs, int(env.max_episode_length)
obs = venv.get_observations()
alive = torch.ones(N, dtype=torch.bool, device=env.device)
rel_log, tip_log, combo_log, zax_log, lift_log = [], [], [], [], []
tip_names = ("right_hand_thumb_2_link", "right_hand_index_1_link", "right_hand_middle_1_link")
tip_ids = [robot.find_bodies((n,))[0][0] for n in tip_names]
end = {}
for t in range(T):
  with torch.no_grad():
    obs, _, dones, _ = venv.step(policy(obs))
  q = quantities(env)
  carried = alive & q.grasped & (q.lift > 0.03)
  if carried.any():
    wq = robot.data.body_link_quat_w[:, wrist]
    rel = quat_apply_inverse(wq, q.cube_w - q.grasp_w)  # cube centre relative to the grasp site, wrist axes
    rel_log.append(rel[carried])
    tips = torch.stack([quat_apply_inverse(wq, robot.data.body_link_pos_w[:, b] - q.grasp_w) for b in tip_ids], 1)
    tip_log.append(tips[carried])
    zw = quat_apply(wq, torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(N, 3))  # wrist z axis in the world
    zax_log.append(zw[carried])
    lift_log.append(torch.stack([q.cube_w[:, 2] - q.rest_z + q.cube_half, q.lift], -1)[carried])
    combo_log.append(torch.stack([q.contact_thumb, q.contact_fingers, q.contact_palm], -1)[carried])
  if t == T - 2:  # last step before the time-out reset
    cq = cube.data.root_link_quat_w
    up = torch.eye(3, device=env.device)
    # tilt = angle between the world z axis and the closest cube face normal
    axes = torch.stack([quat_apply(cq, up[i].expand(N, 3)) for i in range(3)], 1)
    tilt = torch.rad2deg(torch.acos(axes[..., 2].abs().max(-1).values.clamp(max=1.0)))
    end = dict(success=q.success.clone(), on_plate=q.on_plate.clone(), d_xy=q.d_cube_plate_xy.clone(), tilt=tilt,
               alive=alive.clone())
  alive &= ~dones.bool()

rel = torch.cat(rel_log)
d = rel.norm(dim=-1)
print(f"carried samples {len(rel)}: cube centre - grasp site [cm] (wrist axes) mean {(100 * rel.mean(0)).tolist()} "
      f"std {(100 * rel.std(0)).tolist()}; |d| p10/50/90 "
      f"{[round(100 * float(d.quantile(p)), 2) for p in (0.1, 0.5, 0.9)]} cm")
tips = torch.cat(tip_log)
for i, n in enumerate(tip_names):
  print(f"  {n} origin - grasp site [cm] mean {[round(100 * float(x), 2) for x in tips[:, i].mean(0)]}")
zax = torch.cat(zax_log)
print(f"  wrist z axis in the world (index -> middle finger is -z): mean {[round(float(x), 2) for x in zax.mean(0)]}")
c = torch.cat(combo_log)
for k, v in {"thumb+fingers+palm": c.all(-1), "thumb+fingers": c[:, 0] & c[:, 1] & ~c[:, 2],
             "fingers+palm (no thumb)": ~c[:, 0] & c[:, 1] & c[:, 2]}.items():
  print(f"  carried with {k}: {float(v.float().mean()):.2f}")
s, al = end["success"], end["alive"]
dx = end["d_xy"]
print(f"episodes alive at the end {int(al.sum())}/{N}; success at end {float(s.float().mean()):.3f}")
for name, m in (("success", s), ("on_plate & not success", end["on_plate"] & ~s)):
  if m.any():
    print(f"  {name}: n={int(m.sum())}  d_xy p50/p90/max {[round(100 * float(dx[m].quantile(p)), 2) for p in (0.5, 0.9, 1.0)]} cm"
          f"  tilt p50/max {float(end['tilt'][m].median()):.1f}/{float(end['tilt'][m].max()):.1f} deg"
          f"  d_xy > 4 cm: {float((dx[m] > 0.04).float().mean()):.2f}")
