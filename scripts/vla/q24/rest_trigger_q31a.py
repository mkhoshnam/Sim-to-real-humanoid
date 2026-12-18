"""Step 31A, offline replay of a robot-side "task done, return to a stable posture" trigger on the q30i Isaac traces.

The trigger uses only what the controller has on the robot, all from the recorded actor observation:
  armed      the camera object estimate (pelvis frame) once rose > LIFT above its first valid height (object was carried)
  on plate   fresh (age < AGE) valid object and plate estimates, object xy within R_ON of the plate, object z within
             [Z_LO, Z_HI] of the plate estimate
  withdrawn  the right_grasp site from encoder FK (same chain as the Phase 1 gate) farther than D_OUT from the object estimate
  fire       armed and on plate and withdrawn for HOLD consecutive policy steps
Simulator truth (success time, falls, object and body positions) is used only to score the trigger:
  premature  fired before the first true success, or in an episode never successful while the true object was not in the
             plate region at the firing step
  missed     a successful episode without a firing
  lead       for late falls: time from firing to the first step the body centroid went below -4 cm (posture onset)
Usage (on denver): uv run python scripts/vla/q24/rest_trigger_q31a.py [--hold 25] [--d_out 0.10] ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fall_diag_q31a as F  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hold", type=int, default=25)
ap.add_argument("--d_out", type=float, default=0.10)
ap.add_argument("--r_on", type=float, default=0.05)
ap.add_argument("--z_lo", type=float, default=-0.02)
ap.add_argument("--z_hi", type=float, default=0.10)
ap.add_argument("--lift", type=float, default=0.04)
ap.add_argument("--age", type=float, default=0.3)
ap.add_argument("--arms", nargs="*", default=["v17b_lr", "v19c_lr", "v17b_lra", "v19c_lra"])
a = ap.parse_args()
DT = 0.02
spec = json.loads((ROOT / "output/deploy/v17b5400/deploy_spec.json").read_text())
names = spec["observation"]["obs_joint_names"]
default = torch.tensor([spec["joints"][n]["default_pos"] for n in names])
from done_trigger import DoneTrigger  # noqa: E402  (the same class scene_look.py --done_hold runs)


def fire_steps(obs_all, ends):
  """obs_all [T, n, 63] -> firing step per environment (-1: none before its last alive step)."""
  dt_ = DoneTrigger(obs_all.shape[1], names, default, "cpu", hold=a.hold, d_out=a.d_out, r_on=a.r_on, z_lo=a.z_lo,
                    z_hi=a.z_hi, lift=a.lift, age=a.age)
  o = torch.from_numpy(obs_all)
  for t in range(o.shape[0]):
    dt_.update(o[t], t)
  fs = dt_.fire_step.numpy()
  return [int(f) if 0 <= f <= e else -1 for f, e in zip(fs, ends)]


print(f"trigger: hold {a.hold} steps, d_out {a.d_out}, r_on {a.r_on}, z [{a.z_lo}, {a.z_hi}], lift {a.lift}, age {a.age}\n")
print("| arm | successful | fired | missed | latency p50 / p90 s | premature (before success) | fired, never successful | "
      "of those, object truly off the plate | late falls | fired before posture onset | lead p50 s |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for arm in a.arms:
  c = dict(succ=0, fired=0, missed=0, prem=0, fn=0, fn_off=0, lf=0, lf_lead=0)
  lat, lead = [], []
  for s in F.SEEDS:
    f = F.R / f"{arm}_{s}_r0"
    j = json.loads(f.with_suffix(".json").read_text())
    z = np.load(str(f) + "_trace.npz")
    bn = list(z["body_names"])
    ends = [int(np.flatnonzero(z["alive"][:, i])[-1]) for i in range(z["alive"].shape[1])]
    fires = fire_steps(z["obs"], ends)
    for i, e in enumerate(j["episodes"]):
      end, tf = ends[i], fires[i]
      s0 = round(e["t_success"] / DT) - 1 if e["placed_ever"] else -1
      if s0 >= 0:
        c["succ"] += 1
        if tf < 0:
          c["missed"] += 1
        else:
          c["fired"] += 1
          lat.append((tf - s0) * DT)
          c["prem"] += tf < s0
      elif tf >= 0:
        c["fn"] += 1
        t = e["target"]; pk = e["target_plate"]
        pxy = np.array(e["pos"][f"p{pk}"]); ph = e["plates"][pk]["half"]
        c["fn_off"] += np.linalg.norm(z["obj_w"][tf, i, t, :2] - pxy) > ph
      if s0 >= 0 and e["fell"] and not e["success"]:
        c["lf"] += 1
        S = F.episode_series(z, i, bn)
        on = np.flatnonzero(S["cent_off"][s0:end + 1, 0] < -0.04)
        if tf >= 0 and len(on) and tf < s0 + on[0]:
          c["lf_lead"] += 1
          lead.append((s0 + on[0] - tf) * DT)
  lt = np.array(lat)
  print(f"| {arm} | {c['succ']} | {c['fired']} | {c['missed']} | "
        f"{np.median(lt):.2f} / {np.percentile(lt, 90):.2f} | {c['prem']} | {c['fn']} | {c['fn_off']} | {c['lf']} | "
        f"{c['lf_lead']} | {np.median(lead) if lead else float('nan'):.2f} |")
