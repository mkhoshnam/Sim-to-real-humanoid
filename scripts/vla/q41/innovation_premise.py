"""Offline (CPU) premise test for command-predicted feedback gating (frozen v17b; recorded runs only).

1. Predict each encoder reading from the robot's own command history alone (small linear model per joint, fitted on
   MuJoCo replays, then run open-loop: it never reads a measurement). innovation e = reading - prediction.
2. Simulator band tau = q-quantile of |e_MJ - e_IS| under identical commands (Step 35B replays).
3. In closed-loop runs (Step 40 base), how often do innovations leave the band when a finger touches the object
   (recorded contact, used only to grade the test) and when the hand is free?
Usage: .venv/bin/python -B scripts/vla/q41/innovation_premise.py -> output/vla/q41/premise.{md,json}
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "output/vla/q41"
SPEC = json.loads((ROOT / "output/deploy/v17b5400/deploy_spec.json").read_text())
A, O = SPEC["action"], SPEC["observation"]
JOINTS = SPEC["joints"] if isinstance(SPEC["joints"], dict) else eval(SPEC["joints"])
NAMES = O["obs_joint_names"]
DEF = np.array([JOINTS[n]["default_pos"] for n in NAMES])
ARM_IN_OBS = [NAMES.index(n) for n in A["arm_joint_names"]]
HAND_OBS = NAMES[10:]
HAND_FROM_TGT = [A["grasp_joint_names"].index(n) for n in HAND_OBS]
SCALE, OFFSET = np.array(A["arm_scale"]), np.array(A["arm_offset"])
STEP = 0.75 * np.array(A["arm_max_vel_rad_s"]) * 0.02
T = 150
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]


def load(f):
  z = np.load(f)
  return {k: z[k][:T] for k in ("obs", "hand_tgt", "alive") } | {k: z[k][:T] for k in ("c_thumb", "c_fing", "hand_force")
                                                                if k in z.files} | (
    {"bodies": z["contact_bodies"]} if "contact_bodies" in z.files else {})


def commands(d):
  """Joint commands implied by the robot's own past actions: (T, N, 17) in obs joint order, relative to default."""
  obs = d["obs"].astype(np.float64)
  N = obs.shape[1]
  u = np.zeros((T, N, 17))
  cmd = obs[0][:, ARM_IN_OBS] + DEF[ARM_IN_OBS]  # starts at the measured encoders, as on the robot
  for t in range(T):
    if t + 1 < T:
      a = obs[t + 1, :, 40:49]  # action chosen at tick t
      cmd = cmd + np.clip(OFFSET + SCALE * a - cmd, -STEP, STEP)
    u[t][:, ARM_IN_OBS] = cmd - DEF[ARM_IN_OBS]
    u[t][:, 10:] = d["hand_tgt"][t][:, HAND_FROM_TGT] - DEF[10:]
  return u


def fit(data):
  """Per joint: y_t = c0 + c1 y_(t-1) + c2 u_(t-1) + c3 u_(t-2); velocity v_t = d0 + d1 dy_t/dt + d2 v_(t-1)."""
  C, D = np.zeros((17, 4)), np.zeros((17, 3))
  for j in range(17):
    X, y, Xv, v = [], [], [], []
    for d, u in data:
      q, dq, al = d["obs"][:, :, j], d["obs"][:, :, 17 + j], d["alive"].astype(bool)
      m = al[2:]
      X.append(np.stack([np.ones_like(q[2:]), q[1:-1], u[1:-1, :, j], u[:-2, :, j]], -1)[m]); y.append(q[2:][m])
      Xv.append(np.stack([np.ones_like(q[2:]), (q[2:] - q[1:-1]) / 0.02, dq[1:-1]], -1)[m]); v.append(dq[2:][m])
    C[j] = np.linalg.lstsq(np.concatenate(X), np.concatenate(y), rcond=None)[0]
    D[j] = np.linalg.lstsq(np.concatenate(Xv), np.concatenate(v), rcond=None)[0]
  return C, D


def predict(d, u, C, D):
  """Open-loop prediction from commands only. The first two samples are the start pose (measured before moving)."""
  q = d["obs"][:, :, :17].astype(np.float64)
  p = q.copy()
  vh = np.zeros_like(q)
  p[1] = p[0]
  for t in range(2, T):
    p[t] = C[:, 0] + C[:, 1] * p[t - 1] + C[:, 2] * u[t - 1] + C[:, 3] * u[t - 2]
    vh[t] = D[:, 0] + D[:, 1] * (p[t] - p[t - 1]) / 0.02 + D[:, 2] * vh[t - 1]
  return p, vh


def innov(f, C, D):
  d = load(f)
  p, vh = predict(d, commands(d), C, D)
  ep = d["obs"][:, :, :17] - p
  ev = d["obs"][:, :, 17:34] - vh
  return d, ep, ev


def main():
  OUT.mkdir(parents=True, exist_ok=True)
  rep = ROOT / "output/vla/q35/b"
  train = []
  for f in sorted(rep.glob("mj_*_r1_trace.npz")):
    d = load(f)
    train.append((d, commands(d)))
  C, D = fit(train)
  groups = {"finger position": ("p", slice(10, 17)), "finger velocity": ("v", slice(10, 17)),
            "arm position": ("p", ARM_IN_OBS), "arm velocity": ("v", ARM_IN_OBS)}
  cross, raw, own, own_mj = ({g: [] for g in groups} for _ in range(4))
  for f in sorted(rep.glob("mj_*_trace.npz")):
    g2 = rep / ("is_" + f.name[3:])
    dm, pm, vm = innov(f, C, D)
    di, pi, vi = innov(g2, C, D)
    live = (dm["alive"] & di["alive"]).astype(bool)
    live[:2] = False
    for g, (k, cols) in groups.items():
      em, ei = (pm, pi) if k == "p" else (vm, vi)
      col = slice(0, 17) if k == "p" else slice(17, 34)
      cross[g].append(np.abs(em[:, :, cols] - ei[:, :, cols])[live])
      raw[g].append(np.abs(dm["obs"][:, :, col][:, :, cols] - di["obs"][:, :, col][:, :, cols])[live])
      own[g].append(np.abs(em[:, :, cols])[live])
      own_mj[g].append(np.abs(em[:, :, cols])[live])
  # Primary band: MuJoCo only (Isaac stays unseen): 90th percentile of MuJoCo's own innovation, all ticks, no labels.
  # Secondary band (diagnostic): 90th percentile of the MuJoCo-Isaac innovation difference.
  tau = {g: np.quantile(np.concatenate(own_mj[g]), 0.9, axis=0) for g in groups}
  tau_x = {g: np.quantile(np.concatenate(cross[g]), 0.9, axis=0) for g in groups}
  res = {"band_q90": {g: tau[g].tolist() for g in groups}, "band_cross_q90": {g: tau_x[g].tolist() for g in groups},
         "replay": {}, "closed_loop": {}}
  L = ["# Premise test: command-predicted encoder readings (frozen v17b, recorded runs only, first 3 s)", "",
       "## Identical commands (Step 35B): is the command-only prediction good, and how large is the simulator band?", "",
       "| channel | mean abs MJ-IS reading difference | mean abs innovation (MJ and IS vs prediction) | band (90th "
       "percentile of MJ-IS innovation difference, mean over joints) | band used: MuJoCo only (90th percentile of "
       "MuJoCo innovation) |", "|---|---|---|---|---|"]
  for g in groups:
    r = [float(np.concatenate(raw[g]).mean()), float(np.concatenate(own[g]).mean()), float(tau_x[g].mean()),
         float(tau[g].mean())]
    res["replay"][g] = r
    L.append(f"| {g} | {r[0]:.4f} | {r[1]:.4f} | {r[2]:.4f} | {r[3]:.4f} |")
  L += ["", "## Closed loop (Step 40 v17b base, MuJoCo-only band): share of ticks where at least one joint of the group leaves its band", "",
        "| engine | channel | finger touching | hand free, object near or far | ratio |", "|---|---|---|---|---|"]
  for e in ("mj", "is"):
    hit, free = ({g: [] for g in groups} for _ in range(2))
    for sd in (13, 14, 15):
      for o in OBJS:
        d, p, v = innov(ROOT / f"output/vla/q40/full/v17b_{e}_base_{o}_s{sd}_r1_trace.npz", C, D)
        if e == "mj":
          c = (d["c_fing"] | d["c_thumb"]).astype(bool)
        else:
          c = (d["hand_force"] > 1e-3).any(-1)
        al = d["alive"].astype(bool)
        al[:2] = False
        for g, (k, cols) in groups.items():
          x = np.abs((p if k == "p" else v)[:, :, cols])
          out = (x > tau[g]).any(-1)
          hit[g].append(out[c & al]); free[g].append(out[~c & al])
    for g in groups:
      a, b = float(np.concatenate(hit[g]).mean()), float(np.concatenate(free[g]).mean())
      res["closed_loop"][f"{e}/{g}"] = [a, b]
      L.append(f"| {e} | {g} | {a:.0%} | {b:.0%} | {a / max(b, 1e-9):.1f} |")
  (OUT / "premise.md").write_text("\n".join(L) + "\n")
  (OUT / "premise.json").write_text(json.dumps(res, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
