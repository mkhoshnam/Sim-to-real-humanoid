"""Write simulated camera-model frames in the recorded-real format of scripts/real/check_perception.py (tool test).

The true cube / plate positions go into the json as the stand-in for tape measurements (test only).
  uv run python scripts/dev/make_real_format_frames.py [n_frames] [out_dir]
"""

import json
import sys
from pathlib import Path

import imageio.v2 as iio
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse

from g1pp.tasks.pick_place.env_cfg import make_env_cfg

n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
out = Path(sys.argv[2] if len(sys.argv) > 2 else "output/dev/fake_real")
out.mkdir(parents=True, exist_ok=True)
cfg = make_env_cfg(num_envs=n, play=True)
env = ManagerBasedRlEnv(cfg, device="cuda:0")
env.reset()
for _ in range(3):
  env.step(torch.zeros(n, env.action_manager.total_action_dim, device=env.device))
om = env.observation_manager
perc = dict(zip(om.active_terms["actor"], om._group_obs_term_cfgs["actor"]))["objects"].func
d = env.scene["head_cam"].data
rgb = perc.noise.corrupt_rgb(d.rgb[..., :3]).clamp(0, 255).byte().cpu().numpy()
dep = perc.noise.corrupt_depth(d.depth[..., 0]).cpu().numpy()
robot = env.scene["robot"]
wid, _ = robot.find_joints(("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"), preserve_order=True)
wq = robot.data.joint_pos_biased[:, wid].cpu().numpy()
for e in range(n):
  iio.imwrite(out / f"f{e:02d}_color.png", rgb[e])
  iio.imwrite(out / f"f{e:02d}_depth.png", (dep[e] * 1000).clip(0, 65535).astype(np.uint16))
  meta = {"waist_q": wq[e].tolist()}
  for k in ("cube", "plate"):
    p = quat_apply_inverse(robot.data.root_link_quat_w[e:e + 1], env.scene[k].data.root_link_pos_w[e:e + 1] - robot.data.root_link_pos_w[e:e + 1])
    meta[f"{k}_pelvis"] = p[0].tolist()
  (out / f"f{e:02d}.json").write_text(json.dumps(meta))
print("wrote", n, "frames to", out)
