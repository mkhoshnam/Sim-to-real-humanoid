"""Check the raw-sensor actor pipeline (no simulator labels in the actor).

* colour masks (``perception.color_masks`` on the camera-model image) vs the simulator's segmentation, which is
  rendered here for this diagnostic ONLY (it never reaches the actor): precision / recall per object;
* cube / plate estimate error vs the true positions (diagnostic);
* IMU gravity estimate (``g1pp.imu``) vs the true orientation (diagnostic);
* image tiles: camera-model colour image | colour masks  -> output/dev/probe_rgb.png

  uv run python scripts/dev/probe_rgb_imu.py [num_envs] [steps] [action_scale]
"""

import sys
from pathlib import Path

import imageio.v2 as iio
import mujoco
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse

from g1pp.tasks.pick_place.env_cfg import make_env_cfg

ROOT = Path(__file__).resolve().parents[2]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
T = int(sys.argv[2]) if len(sys.argv) > 2 else 60
ASCALE = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6  # random action scale (0 = hold the start pose)
cfg = make_env_cfg(num_envs=N, play=True)
for s in cfg.scene.sensors:
  if s.name == "head_cam":
    s.data_types = ("rgb", "depth", "segmentation")  # segmentation: diagnostic only
env = ManagerBasedRlEnv(cfg, device="cuda:0")
env.reset()
om = env.observation_manager
names = om.active_terms["actor"]
terms = dict(zip(names, om._group_obs_term_cfgs["actor"]))
perc, imu = terms["objects"].func, terms["imu"].func
m = env.sim.mj_model
gid = {"cube": m.geom("cube/cube_geom").id, "plate": m.geom("plate/plate_geom").id}
robot, cube, plate = env.scene["robot"], env.scene["cube"], env.scene["plate"]
stats = {k: [] for k in ("cube_prec", "cube_rec", "plate_prec", "plate_rec", "cube_err", "plate_err", "grav_err_deg")}
rng = torch.Generator(device="cuda:0").manual_seed(0)
for t in range(T):
  act = ASCALE * torch.randn(N, env.action_manager.total_action_dim, device=env.device, generator=rng)
  env.step(act)
  seg = env.scene["head_cam"].data.segmentation
  is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
  for k in ("cube", "plate"):
    gt = is_geom & (seg[..., 0] == gid[k])
    mk = perc.debug[f"mask_{k}"]
    tp = (gt & mk).sum((1, 2)).float()
    has = gt.sum((1, 2)) >= 4
    stats[f"{k}_prec"] += (tp / mk.sum((1, 2)).clamp(min=1))[mk.sum((1, 2)) > 0].tolist()
    stats[f"{k}_rec"] += (tp / gt.sum((1, 2)).clamp(min=1))[has].tolist()
    true_p = quat_apply_inverse(robot.data.root_link_quat_w, env.scene[k].data.root_link_pos_w - robot.data.root_link_pos_w)
    raw, ok = perc.debug[f"{k}_raw"], perc.debug[f"{k}_raw_valid"]
    stats[f"{k}_err"] += (raw - true_p).norm(dim=-1)[ok].tolist()
    stats.setdefault(f"{k}_detect", []).extend(ok[has].float().tolist())  # valid estimate | visible (>=4 px)
  g_est = imu.est.g
  g_true = robot.data.projected_gravity_b
  ang = torch.rad2deg(torch.acos((g_est * g_true).sum(-1).clamp(-1, 1)))
  stats["grav_err_deg"] += ang.tolist()
  stats.setdefault("true_tilt_deg", []).extend(torch.rad2deg(torch.acos((-g_true[:, 2]).clamp(-1, 1))).tolist())
  stats.setdefault("fell", []).append(float(env.termination_manager.get_term("robot_fell").float().mean()))
for k, v in stats.items():
  v = np.array(v)
  print(f"{k:14s} n={len(v):5d} mean {v.mean():.3f} p5 {np.percentile(v, 5):.3f} p50 {np.median(v):.3f} p95 {np.percentile(v, 95):.3f}")
rgb = perc.debug["rgb"][:16].clamp(0, 255).byte().cpu().numpy()
mc, mp = perc.debug["mask_cube"][:16].cpu().numpy(), perc.debug["mask_plate"][:16].cpu().numpy()
mimg = np.zeros_like(rgb)
mimg[mc] = (255, 0, 0)
mimg[mp] = (0, 80, 255)
pairs = [np.concatenate([rgb[i], mimg[i]], 1) for i in range(16)]
tile = np.concatenate([np.concatenate(pairs[r * 4:(r + 1) * 4], 1) for r in range(4)], 0)
out = ROOT / "output/dev"
out.mkdir(parents=True, exist_ok=True)
iio.imwrite(out / "probe_rgb.png", tile)
print("saved", out / "probe_rgb.png")
