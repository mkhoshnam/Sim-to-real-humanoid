"""Step 43: what do the camera shape inputs add, before the hand touches the object? Offline evaluation only.

  uv run python scripts/vla/q43/check_shape.py [--envs 1024] [--resets 8]

Runs the V20b world (rendered RGB-D, camera noise, latency) with the arm held at its start pose and reads the object
position and shape inputs exactly as the policy gets them. Small readout networks are then fitted to the simulator's
truth (used here only, to measure information; no readout is part of the robot) with and without the shape inputs.
"""
import argparse

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import g1pp.tasks  # noqa: F401
from g1pp import perception as P
from g1pp.tasks.pick_place.mdp.common import object_support_half
from g1pp.tasks.pick_place.mdp.events import task_state

ap = argparse.ArgumentParser()
ap.add_argument("--envs", type=int, default=1024)
ap.add_argument("--resets", type=int, default=8)
ap.add_argument("--out", default="output/vla/q43/shape_check.npz")
a = ap.parse_args()

torch.manual_seed(0)
cfg = load_env_cfg("G1-Dex3-PickPlace-Cam-V20b")
cfg.scene.num_envs = a.envs
cfg.seed = 0
env = ManagerBasedRlEnv(cfg, device="cuda:0")
gs, mj = env.sim.model.geom_size, env.sim.mj_model
g_box, g_cyl = mj.geom("cube/cube_geom").id, mj.geom("cube/cyl_geom").id
rows = []
zero = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
for _ in range(a.resets):
  env.reset()
  for _ in range(14):
    obs = env.step(zero)[0]["actor"]
  assert obs.shape[1] == 63 + P.SHAPE_DIM, obs.shape
  st = task_state(env)
  q = env.scene["cube"].data.root_link_quat_w
  tilt = torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
  rows.append(torch.cat([obs[:, 50:55], obs[:, 63:], (2 * object_support_half(env, q))[:, None],
                         torch.where(st["shape_cyl"], 2 * gs[:, g_cyl, 0], 2 * gs[:, g_box, 0])[:, None],
                         st["shape_cyl"].float()[:, None], st["lying"].float()[:, None], tilt[:, None]], 1).cpu())
env.close()
d = torch.cat(rows).numpy()
np.savez(a.out, d=d)
pos, shape, H, W, cyl, lying, tilt = d[:, :5], d[:, 5:5 + P.SHAPE_DIM], *d[:, 5 + P.SHAPE_DIM:].T
ok = (np.abs(tilt - 90 * lying) < 10) & (shape[:, -2] > 0.5)
print(f"samples {len(d)}, shape inputs valid {np.mean(shape[:, -2] > 0.5):.3f}, used (valid and untouched) {ok.sum()}")


def readout(X, y, binary):
  torch.manual_seed(1)
  X, y = torch.tensor(X, device="cuda:0").float(), torch.tensor(y, device="cuda:0").float()
  n = len(y)
  tr, te = torch.arange(n) % 4 != 0, torch.arange(n) % 4 == 0
  m, s = X[tr].mean(0), X[tr].std(0) + 1e-6
  X = (X - m) / s
  ym, ys = (0.0, 1.0) if binary else (y[tr].mean(), y[tr].std() + 1e-6)
  net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 128), torch.nn.ELU(), torch.nn.Linear(128, 128), torch.nn.ELU(),
                            torch.nn.Linear(128, 1)).cuda()
  opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
  Xtr, ytr = X[tr], (y[tr] - ym) / ys
  for _ in range(600):
    i = torch.randint(0, len(ytr), (512,), device="cuda:0")
    out = net(Xtr[i])[:, 0]
    loss = (torch.nn.functional.binary_cross_entropy_with_logits(out, ytr[i]) if binary
            else torch.nn.functional.smooth_l1_loss(out, ytr[i]))
    opt.zero_grad(), loss.backward(), opt.step()
  with torch.no_grad():
    out = net(X[te])[:, 0]
  if binary:
    return float(((out > 0) == (y[te] > 0.5)).float().mean())
  return float((out * ys + ym - y[te]).abs().median())


sets = {"position only": pos, "position + overall spread (8)": np.c_[pos, shape[:, :8]], "position + all shape": np.c_[pos, shape]}
for name, y, binary in (("height, median error mm", 1000 * H, False), ("width, median error mm", 1000 * W, False),
                        ("lying, accuracy", lying, True), ("cylinder or box, accuracy", cyl, True)):
  print(f"{name:28s} " + " | ".join(f"{k}: {readout(X[ok], y[ok], binary):.3f}" for k, X in sets.items()))
