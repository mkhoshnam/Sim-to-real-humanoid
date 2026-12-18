"""Step 31A, offline: what happens between a successful placement and a later robot fall (Isaac, q30i repeat-0 traces).

Simulator state (root pose, body positions, object pose) is used for scoring and diagnosis only; nothing here feeds a
controller. Groups per arm, from the repeat-0 traces of output/vla/q30i:
  LF  late fall: placed_ever, fell, not kept at the end
  K   kept: success at the end (control)
Alignment: s0 = first-success sample (t_success / 0.02 - 1, as in the reviewer's check). For LF the end is the last alive
sample. Windows: A = first 2 s after s0; Z = last 2 s before the end (LF) or the same time after s0 as the LF median
(K, so both are compared at a matched time since placement).
Quantities: pelvis tilt, pelvis height; feet (ankle roll links) horizontal slip since step 0 and lift; pelvis / torso /
body-centroid offset from the midpoint of the feet in the heading frame (forward, lateral); right wrist position
relative to the pelvis; waist joints (encoders); joint-speed norm (encoders); action change per step; gripper command;
grasp-point distance to the target; camera estimate validity.
Usage: python fall_diag_q31a.py [arm ...]   (default: all four q30i arms)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "output/vla/q30i"
ARMS = sys.argv[1:] or ["v17b_lr", "v19c_lr", "v17b_lra", "v19c_lra"]
SEEDS = range(11000, 11008)
DT = 0.02
W = 100  # 2 s


def quat_tilt(q):
  zz = 1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2)
  return np.degrees(np.arccos(np.clip(zz, -1, 1)))


def yaw(q):
  w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
  return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def episode_series(z, i, names):
  bi = {n: k for k, n in enumerate(names)}
  b = z["bodies"][:, i]
  rq = z["root_q"][:, i]
  feet = 0.5 * (b[:, bi["left_ankle_roll_link"]] + b[:, bi["right_ankle_roll_link"]])
  h = yaw(rq)
  c, s = np.cos(h), np.sin(h)

  def head(v):  # world xy -> (forward, lateral) in the pelvis heading frame
    return np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]], 1)

  lf, rf = b[:, bi["left_ankle_roll_link"]], b[:, bi["right_ankle_roll_link"]]
  obs, act = z["obs"][:, i], z["act"][:, i]
  da = np.r_[0.0, np.linalg.norm(np.diff(act, axis=0), axis=1)]
  return dict(
      tilt=quat_tilt(rq), height=z["root_w"][:, i, 2],
      slip=np.maximum(np.linalg.norm(lf[:, :2] - lf[0, :2], axis=1), np.linalg.norm(rf[:, :2] - rf[0, :2], axis=1)),
      lift=np.maximum(lf[:, 2] - lf[0, 2], rf[:, 2] - rf[0, 2]),
      pelvis_off=head(b[:, bi["pelvis"], :2] - feet[:, :2]),
      torso_off=head(b[:, bi["torso_link"], :2] - feet[:, :2]),
      cent_off=head(b[:, :, :2].mean(1) - feet[:, :2]),
      wrist=np.c_[head(b[:, bi["right_wrist_yaw_link"], :2] - b[:, bi["pelvis"], :2]),
                  b[:, bi["right_wrist_yaw_link"], 2] - b[:, bi["pelvis"], 2]],
      waist=obs[:, 0:3], jspeed=np.linalg.norm(obs[:, 17:34], axis=1), arm_speed=np.linalg.norm(obs[:, 20:27], axis=1),
      gyro=np.linalg.norm(obs[:, 34:37], axis=1), dact=da, gc=z["gc"][:, i], dg=z["d_g"][:, i], est_ok=obs[:, 53])


def main():
  rows = {}
  for arm in ARMS:
    G = {"LF": [], "K": []}
    for s in SEEDS:
      f = R / f"{arm}_{s}_r0"
      j = json.loads(f.with_suffix(".json").read_text())
      z = np.load(str(f) + "_trace.npz")
      names = list(z["body_names"])
      alive = z["alive"]
      for i, e in enumerate(j["episodes"]):
        if not e["placed_ever"]:
          continue
        s0 = round(e["t_success"] / DT) - 1
        end = int(np.flatnonzero(alive[:, i])[-1])
        grp = "LF" if (e["fell"] and not e["success"]) else ("K" if e["success"] else None)
        if grp is None:
          continue
        G[grp].append(dict(seed=s, env=i, s0=s0, end=end, ser=episode_series(z, i, names),
                           target=e["objects"][e["target"]]["kind"] + f" {round(e['objects'][e['target']]['dims'][-1] * 1000)}"))
    rows[arm] = G
  lf_dt = np.median([g["end"] - g["s0"] for a in rows for g in rows[a]["LF"]]) if any(rows[a]["LF"] for a in rows) else 300
  print(f"# Step 31A: after placement (repeat-0 traces; LF median time to fall {lf_dt * DT:.2f} s)\n")

  def win(g, which):
    s0, end = g["s0"], g["end"]
    if which == "A":
      return slice(s0, min(s0 + W, end + 1))
    if which == "Z":
      e = end if g["kind"] == "LF" else min(s0 + int(lf_dt), end)
      return slice(max(s0, e - W), e + 1)
    return slice(0, max(1, s0))  # P: before placement (whole episode up to s0)

  Q = [("tilt", "pelvis tilt deg", lambda x: x), ("height", "pelvis z m", lambda x: x),
       ("slip", "max foot slip cm", lambda x: 100 * x), ("lift", "max foot lift cm", lambda x: 100 * x),
       ("pelvis_off", "pelvis fwd off feet cm", lambda x: 100 * x[:, 0]),
       ("pelvis_off", "pelvis lat off feet cm", lambda x: 100 * x[:, 1]),
       ("cent_off", "body centroid fwd cm", lambda x: 100 * x[:, 0]),
       ("cent_off", "body centroid lat cm", lambda x: 100 * x[:, 1]),
       ("wrist", "wrist fwd of pelvis cm", lambda x: 100 * x[:, 0]), ("wrist", "wrist lat cm", lambda x: 100 * x[:, 1]),
       ("wrist", "wrist z rel pelvis cm", lambda x: 100 * x[:, 2]),
       ("waist", "waist yaw rad", lambda x: x[:, 0]), ("waist", "waist roll rad", lambda x: x[:, 1]),
       ("waist", "waist pitch rad", lambda x: x[:, 2]),
       ("jspeed", "joint speed norm", lambda x: x), ("arm_speed", "arm joint speed", lambda x: x),
       ("gyro", "gyro norm rad/s", lambda x: x), ("dact", "action change/step", lambda x: x),
       ("gc", "gripper cmd", lambda x: x), ("dg", "grasp pt to target cm", lambda x: 100 * x),
       ("est_ok", "object estimate valid", lambda x: x)]
  for arm, G in rows.items():
    for k in G:
      for g in G[k]:
        g["kind"] = k
    print(f"## {arm}: LF n={len(G['LF'])}, K n={len(G['K'])}\n")
    print("| quantity | LF at placement (A) | LF last 2 s (Z) | K first 2 s (A) | K matched time (Z) | LF end value | K end-of-Z value |")
    print("|---|---|---|---|---|---|---|")
    for key, label, fn in Q:
      def med(grp, which, stat="mean"):
        v = []
        for g in G[grp]:
          x = fn(g["ser"][key][win(g, which)])
          v.append(x[-1] if stat == "last" else (np.abs(x).max() if stat == "absmax" else x.mean()))
        return np.median(v) if v else np.nan
      print(f"| {label} | {med('LF', 'A'):.3f} | {med('LF', 'Z'):.3f} | {med('K', 'A'):.3f} | {med('K', 'Z'):.3f} | "
            f"{med('LF', 'Z', 'last'):.3f} | {med('K', 'Z', 'last'):.3f} |")
    print()
    if G["LF"]:
      print("LF cases: seed env target | t fall after success s | foot slip at end cm | tilt at end deg | wrist fwd at end cm | waist yaw end | gc end | dg end cm")
      for g in G["LF"]:
        S, e = g["ser"], g["end"]
        print(f"  {g['seed']} {g['env']:2d} {g['target']:13s} | {(e - g['s0']) * DT:5.2f} | {100 * S['slip'][e]:5.1f} | "
              f"{S['tilt'][e]:5.1f} | {100 * S['wrist'][e, 0]:5.1f} | {S['waist'][e, 0]:+.2f} | {S['gc'][e]:+.2f} | {100 * S['dg'][e]:5.1f}")
      print()


if __name__ == "__main__":
  main()
