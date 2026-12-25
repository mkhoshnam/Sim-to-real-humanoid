"""Switch task: what the camera code reads, against the simulator's truth (scoring only), and a look at the images.

  uv run python scripts/dev/probe_switch.py --envs 256 --resets 4
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mjlab  # noqa: F401  (loads the task packages first)
import numpy as np
import torch
from PIL import Image

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from g1pp.tasks.switch.env_cfg import make_env_cfg

OUT = Path(__file__).resolve().parents[2] / "output/inspect/knob"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--envs", type=int, default=256)
  ap.add_argument("--resets", type=int, default=4)
  ap.add_argument("--size", default=None, help="WxH camera override")
  a = ap.parse_args()
  cfg = make_env_cfg(play=True, num_envs=a.envs)
  if a.size:
    cfg.scene.sensors[0].width, cfg.scene.sensors[0].height = (int(v) for v in a.size.split("x"))
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  robot, sw = env.scene["robot"], env.scene["switch"]
  term = next(t.func for n, t in zip(env.observation_manager._group_obs_term_names["actor"],
                                     env.observation_manager._group_obs_term_cfgs["actor"]) if n == "switch")
  zero = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
  rec = {"plate_ok": [], "lever_ok": [], "centre": [], "normal": [], "angle": []}
  shots = []
  for k in range(a.resets):
    env.reset()
    for _ in range(3):
      env.step(zero)
    term.stream.tick = 0
    term(env)  # one capture now; read the raw detection
    d = term.debug
    pid, lid = sw.find_bodies(("panel", "lever"), preserve_order=True)[0]
    bp, bq = robot.data.root_link_pos_w, robot.data.root_link_quat_w
    true_c = quat_apply_inverse(bq, sw.data.body_link_pos_w[:, pid] - bp)
    out_w = quat_apply(sw.data.body_link_quat_w[:, pid], torch.tensor((-1.0, 0, 0), device=env.device).expand(env.num_envs, 3))
    true_n = quat_apply_inverse(bq, out_w)
    q = sw.data.joint_pos[:, 0]
    seen = torch.atan2(d["lever"][:, 0], d["lever"][:, 1]) / 2
    err = torch.remainder(seen - q + math.pi / 2, math.pi) - math.pi / 2
    rec["plate_ok"].append(d["plate_ok"].float().cpu())
    rec["lever_ok"].append(d["lever_ok"].float().cpu())
    rec["centre"].append((d["plate"][:, :3] - true_c).norm(dim=-1)[d["plate_ok"]].cpu())
    rec["normal"].append(torch.acos((d["plate"][:, 3:] * true_n).sum(-1).clamp(-1, 1))[d["plate_ok"]].cpu())
    rec["angle"].append(err[d["lever_ok"]].abs().cpu())
    if k == 0:
      shots = d["rgb"][:12].clamp(0, 255).byte().cpu().numpy()
  cat = {k: torch.cat(v) for k, v in rec.items()}
  print(f"camera {cfg.scene.sensors[0].width}x{cfg.scene.sensors[0].height}, {a.envs * a.resets} scenes")
  print(f"plate found {cat['plate_ok'].mean():.1%}, lever read {cat['lever_ok'].mean():.1%}")
  for name, k, scale, unit in (("plate centre", "centre", 100, "cm"), ("panel direction", "normal", 180 / math.pi, "deg"),
                               ("lever angle", "angle", 180 / math.pi, "deg")):
    x = cat[k] * scale
    print(f"{name}: median {x.median():.2f} {unit}, 90% below {x.quantile(0.9):.2f}, 99% below {x.quantile(0.99):.2f}")
  wrong = (cat["angle"] > math.radians(30)).float().mean()
  print(f"lever angle off by more than 30 deg: {wrong:.1%}")
  t = time.time()
  for _ in range(100):
    env.step(torch.randn_like(zero) * 0.3)
  print(f"{a.envs * 100 / (time.time() - t):.0f} env-steps/s")
  if len(shots):
    big = np.concatenate([np.concatenate(list(shots[i:i + 4]), axis=1) for i in range(0, 12, 4)], axis=0)
    Image.fromarray(big).resize((big.shape[1] * 3, big.shape[0] * 3), Image.NEAREST).save(OUT / "tmp_switch_views.png")


if __name__ == "__main__":
  main()
