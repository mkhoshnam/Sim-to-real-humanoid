"""Step 30 diagnosis with orientations (offline; simulator state used for scoring only, never by any controller).

Replaces the height-only labels of grasp_diag_q30.py, whose 'tipped on the plate' band could not tell a tall block lying
on its side on the 12 mm plate from one standing on the table (review of Step 28A). Needs traces recorded with
--trace --diag_quat (scene_look.py), e.g. output/vla/q30/diag30_*_r0.

Per request (target object, abstained requests excluded), the first failure stage and the target's final state:
  tilt          angle between the object's own z axis and world z (quaternion); 'tipped' = tilt > 45 deg
  not reached   grasp point never within 4 cm
  never closed  reached, the gripper never closed near it
  closed, no lift: pushed  (moved > 3 cm horizontally while the hand was within 8 cm, before any lift)
                   slipped (neither)
  tipped before lift    tilt > 30 deg before any lift (knocked over during the reach/grasp), lifted or not
  dropped in transport  lifted, never placed (object back below 1 cm above its start away from the hand)
  placed, then lost: by final state, and whether it moved > 2 cm while the hand was still within 15 cm after release
                     (withdrawal push), tipped after release, or rolled (cylinder lying, > 5 cm travel with the hand away)
Final states: on the plate region upright / tipped, on the table upright / tipped, off the table. Plate position is
the episode's start position (plates can be pushed; noted as a limit).
Usage: python grasp_diag_q30b.py [glob relative to output/vla, default q30/diag30_*_r0]
"""
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
pat = sys.argv[1] if len(sys.argv) > 1 else "q30/diag30_*_r0"
SIZE = {0.058: "54x58", 0.070: "46x70", 0.046: "64x46", 0.052: "58x52"}
TIP = np.deg2rad(45)


def tilt(q):  # q [..., 4] (w, x, y, z) -> angle of body z from world z
    zz = 1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2)
    return np.arccos(np.clip(zz, -1, 1))


C = defaultdict(Counter)
F = defaultdict(Counter)  # final state of lost requests by first failure stage
files = sorted(glob.glob(str(ROOT / "output/vla" / f"{pat}.json")))
for f in files:
  tf = f.replace(".json", "_trace.npz")
  if not Path(tf).exists():
    continue
  j = json.loads(Path(f).read_text()); z = np.load(tf)
  if "obj_q" not in z.files:
    print("no orientations in", tf); continue
  ow, oq, dg, gc, car = z["obj_w"], z["obj_q"], z["d_g"], z["gc"], z["carried"]
  for i, e in enumerate(j["episodes"]):
    if j["summary"]["look"][i]["final"] == "abstain":
      continue
    t = e["target"]; kind = e["objects"][t]["kind"]; h = e["objects"][t]["dims"][-1]
    key = f"{SIZE.get(round(h, 3), '?')} {kind}"
    c = C[key]; c["n"] += 1
    p, ti, d = ow[:, i, t], tilt(oq[:, i, t]), dg[:, i]
    z0, xy0 = p[0, 2], p[0, :2]
    dz = p[:, 2] - z0
    dxy = np.linalg.norm(p[:, :2] - xy0, axis=1)
    pk = e["target_plate"]; pxy = np.array(e["pos"][f"p{pk}"]); ph = e["plates"][pk]["half"]
    # final state
    fz, ft = dz[-1], ti[-1]
    on_pl = np.linalg.norm(p[-1, :2] - pxy) < ph
    if fz < -0.05:
      fin = "off table"
    else:
      fin = ("plate " if on_pl else "table ") + ("tipped" if ft > TIP else "upright")
    if e["success"]:
      c["kept"] += 1; continue
    if e["fell"]:
      stage = "robot fell"
    elif e.get("first_lifted", -1) not in (-1, t):
      stage = "wrong object lifted"
    elif d.min() >= 0.04:
      stage = "not reached"
    else:
      lifted = dz > 0.03
      t_lift = int(np.argmax(lifted)) if lifted.any() else len(dz)
      pre = slice(0, t_lift)
      closed = bool(((gc[:, i] > -0.5) & (d < 0.05)).any())
      fd = j["summary"]["timing_audit"]["first_drive"][i]
      tip_t = int(np.argmax(ti[pre] > np.deg2rad(30))) if (ti[pre] > np.deg2rad(30)).any() else -1
      if 0 <= tip_t and (fd < 0 or tip_t < fd):
        stage = "tipped before handoff"
      elif tip_t >= 0:
        stage = "tipped before lift" + ("" if lifted.any() else " (not lifted)")
      elif not lifted.any():
        if not closed:
          stage = "never closed"
        elif ((dxy[pre] > 0.03) & (d[pre] < 0.08)).any():
          stage = "closed, no lift: pushed"
        else:
          stage = "closed, no lift: slipped"
      elif not e["placed_ever"]:
        stage = "dropped in transport"
      else:
        # release: the step after the grasp point was last within 5 cm of the object (trace 'carried' is latched)
        ci = np.where(d < 0.05)[0]
        t_rel = int(ci[-1]) + 1 if len(ci) else t_lift
        post = np.arange(len(d)) >= t_rel
        moved = np.linalg.norm(p[:, :2] - p[min(t_rel, len(p) - 1), :2], axis=1)
        if ti[min(t_rel, len(ti) - 1)] > TIP:
          stage = "placed, lost: tipped at release"
        elif (post & (d < 0.15) & (moved > 0.02)).any():
          stage = "placed, lost: pushed while withdrawing"
        elif ti[min(t_rel, len(ti) - 1)] <= TIP < ft:
          stage = "placed, lost: tipped after release"
        elif kind == "cylinder" and ft > np.deg2rad(60) and moved[-1] > 0.05:
          stage = "placed, lost: rolled"
        else:
          stage = "placed, lost: other"
    c[stage] += 1
    F[stage][fin] += 1

stages = ["robot fell", "wrong object lifted", "not reached", "tipped before handoff", "tipped before lift (not lifted)", "tipped before lift",
          "never closed", "closed, no lift: pushed", "closed, no lift: slipped", "dropped in transport",
          "placed, lost: tipped at release", "placed, lost: pushed while withdrawing", "placed, lost: tipped after release", "placed, lost: rolled",
          "placed, lost: other", "kept"]
print(f"{len(files)} runs ({pat}); abstained requests excluded; simulator state for scoring only")
print("| stage | " + " | ".join(sorted(C)) + " | all |")
print("|---|" + "---|" * (len(C) + 1))
for k in ["n"] + stages:
  vals = [int(C[g][k]) for g in sorted(C)]
  print(f"| {k} | " + " | ".join(map(str, vals)) + f" | {sum(vals)} |")
print()
fins = ["plate upright", "plate tipped", "table upright", "table tipped", "off table"]
print("| first failure stage | " + " | ".join(fins) + " |")
print("|---|" + "---|" * len(fins))
for k in stages[:-1]:
  if sum(F[k].values()):
    print(f"| {k} | " + " | ".join(str(F[k][x]) for x in fins) + " |")
