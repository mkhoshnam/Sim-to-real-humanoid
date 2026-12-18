"""v17 evaluation: one episode per env with the v17 realism world (camera AE lag / blur / depth warp, blocks +
cylinders, plate size, mid-carry slips). Success is split by object kind (block / standing / lying cylinder), plate
size and slip (recovery = success after a slip). Sim truth is read here for scoring only.

  uv run python scripts/dev/check_v17.py --run <run dir> --checkpoint model_N.pt [--level 4] [--num_envs 128]
         [--seed 1] [--no_realism] [--frames output/dev/v17] [--out result.json]

--no_realism runs the v15 world (same script, for paired comparisons). Last line printed: "RESULT {json}".
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from g1pp.tasks.pick_place.env_cfg import make_env_cfg
from g1pp.tasks.pick_place.mdp import quantities
from g1pp.tasks.pick_place.mdp.common import plate_half
from g1pp.tasks.pick_place.mdp.pusher import push_state
from g1pp.tasks.pick_place.rl_cfg import runner_cfg_for_checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--level", type=int, default=4)
ap.add_argument("--num_envs", type=int, default=128)
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--no_realism", action="store_true")
ap.add_argument("--slip_p", type=float, default=None, help="override the slip probability (v17 default 0.25)")
ap.add_argument("--frames", default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()
if a.seed is not None:
  torch.manual_seed(a.seed)

cfg = make_env_cfg(num_envs=a.num_envs, push_level=a.level, body_safety=1.0, realism=not a.no_realism)
if a.seed is not None:
  cfg.seed = a.seed
cfg.events.pop("push")
if a.slip_p is not None:
  cfg.events["reset_pusher"].params["slip_p"] = a.slip_p
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)
runner = MjlabOnPolicyRunner(venv, asdict(runner_cfg_for_checkpoint(str(Path(a.run) / a.checkpoint))), device="cuda:0")
runner.load(str(Path(a.run) / a.checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
om = env.observation_manager
perc = dict(zip(om._group_obs_term_names["actor"], om._group_obs_term_cfgs["actor"]))["objects"].func
ps, st = push_state(env), env._g1pp_state

N, T, dev = env.num_envs, int(env.max_episode_length), env.device
obs = venv.get_observations()
alive = torch.ones(N, dtype=torch.bool, device=dev)
succ, fell, dropped = (torch.zeros(N, dtype=torch.bool, device=dev) for _ in range(3))
grasp_ever = torch.zeros(N, dtype=torch.bool, device=dev)
regrasp = torch.zeros(N, dtype=torch.bool, device=dev)  # grasped again after a slip
knocked = torch.zeros(N, dtype=torch.bool, device=dev)
vmax = torch.zeros(N, device=dev)  # fastest object speed (physics sanity: slips must not fling it)
nonfinite = torch.zeros(N, dtype=torch.bool, device=dev)
slip = torch.zeros(N, dtype=torch.bool, device=dev)  # (ps["slipped"] is cleared by the auto-reset at the end)
was_grasped = torch.zeros(N, dtype=torch.bool, device=dev)
rest_err = []
saved = 0
cyl, lying = st["shape_cyl"].clone(), st["lying"].clone()
pw = plate_half(env)[:, 0].clone() * 2
for t in range(T):
  with torch.no_grad():
    obs, _, dones, _ = venv.step(policy(obs))
  q = quantities(env)
  if t == 10:  # settled spawn, before the hand arrives: object at rest on the table at its support height?
    rest_err = (q.cube_w[:, 2] - q.rest_z).abs()
  if a.frames and saved < 8 and t in (5, 60, 150, 300):
    import imageio

    Path(a.frames).mkdir(parents=True, exist_ok=True)
    for e in (0, 1):
      img = perc.debug["rgb"][e].clamp(0, 255).byte().cpu().numpy()
      m = perc.debug["mask_cube"][e].cpu().numpy()
      mp = perc.debug["mask_plate"][e].cpu().numpy()
      mk = np.stack([m * 255, np.zeros_like(m, dtype=np.float32), mp * 255], -1).astype(np.uint8)
      big = np.concatenate([img, mk], 1).repeat(4, 0).repeat(4, 1)
      kind = "lying" if bool(lying[e]) else ("cyl" if bool(cyl[e]) else "box")
      imageio.imwrite(f"{a.frames}/e{e}_{kind}_t{t}.png", big)
      saved += 1
  vmax = torch.where(alive, torch.maximum(vmax, torch.nan_to_num(q.cube_vel_w.norm(dim=-1), nan=1e3)), vmax)
  nonfinite |= alive & ~torch.isfinite(q.cube_w).all(-1)
  slipped_now = ps["slipped"] & alive
  slip |= slipped_now
  knocked |= slipped_now & (q.lift < 0.01)  # the slip put it back down (table / plate)
  regrasp |= slipped_now & q.grasped & ~was_grasped & (ps["slip_t"] == 0)
  was_grasped = torch.where(alive, q.grasped, was_grasped)
  succ |= alive & q.success
  grasp_ever |= alive & q.grasped
  fell |= alive & env.termination_manager.get_term("robot_fell")
  dropped |= alive & env.termination_manager.get_term("cube_dropped")
  alive &= ~dones.bool()


def rate(m):
  return float(succ[m].float().mean()) if m.any() else float("nan")


box = ~cyl
small = pw < 0.14
res = {"run": a.run, "checkpoint": a.checkpoint, "level": a.level, "seed": a.seed, "realism": not a.no_realism,
       "num_envs": N, "success": rate(torch.ones_like(succ)), "fell": float(fell.float().mean()),
       "dropped_off_table": float(dropped.float().mean()), "grasp_ever": float(grasp_ever.float().mean()),
       "succ_box": rate(box), "succ_cyl_standing": rate(cyl & ~lying), "succ_cyl_lying": rate(cyl & lying),
       "n_box": int(box.sum()), "n_cyl_standing": int((cyl & ~lying).sum()), "n_cyl_lying": int((cyl & lying).sum()),
       "succ_plate_small": rate(small), "succ_plate_large": rate(~small), "n_plate_small": int(small.sum()),
       "dropped_box": float(dropped[box].float().mean()), "dropped_cyl_standing": float(dropped[cyl & ~lying].float().mean()),
       "dropped_cyl_lying": float(dropped[cyl & lying].float().mean()) if (cyl & lying).any() else float("nan"),
       "slipped": float(slip.float().mean()), "succ_after_slip": rate(slip),
       "knocked_down_by_slip": float(knocked[slip].float().mean()) if slip.any() else float("nan"), "succ_no_slip": rate(~slip),
       "regrasp_after_slip": float(regrasp[slip].float().mean()) if slip.any() else float("nan"),
       "object_speed_max_p99": float(vmax.quantile(0.99)), "object_speed_max": float(vmax.max()),
       "object_speed_max_slip_p50": float(vmax[slip].median()) if slip.any() else float("nan"),
       "nonfinite_eps": int(nonfinite.sum()),
       "spawn_rest_err_p99_mm": float(torch.as_tensor(rest_err).quantile(0.99)) * 1000 if len(rest_err) else None}
print(f"success {res['success']:.3f} | box {res['succ_box']:.3f} ({res['n_box']}) cyl standing "
      f"{res['succ_cyl_standing']:.3f} ({res['n_cyl_standing']}) lying {res['succ_cyl_lying']:.3f} ({res['n_cyl_lying']})"
      f" | plate <14 cm {res['succ_plate_small']:.3f} ({res['n_plate_small']}) >=14 cm {res['succ_plate_large']:.3f}")
print(f"object speed max p99 {res['object_speed_max_p99']:.2f} m/s (max {res['object_speed_max']:.2f}, slipped p50 "
      f"{res['object_speed_max_slip_p50']:.2f}), non-finite episodes {res['nonfinite_eps']}")
print(f"dropped off the table: box {res['dropped_box']:.3f} cyl standing {res['dropped_cyl_standing']:.3f} lying "
      f"{res['dropped_cyl_lying']:.3f}")
print(f"slipped {res['slipped']:.3f}: success after slip {res['succ_after_slip']:.3f} (knocked down "
      f"{res['knocked_down_by_slip']:.3f}, regrasped {res['regrasp_after_slip']:.3f}), no slip {res['succ_no_slip']:.3f} | fell {res['fell']:.3f} dropped "
      f"{res['dropped_off_table']:.3f} | spawn rest error p99 {res['spawn_rest_err_p99_mm']:.1f} mm")
if a.out:
  Path(a.out).parent.mkdir(parents=True, exist_ok=True)
  Path(a.out).write_text(json.dumps(res, indent=1))
print("RESULT " + json.dumps(res))
