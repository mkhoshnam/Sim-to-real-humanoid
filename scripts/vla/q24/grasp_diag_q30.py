"""Step 30 diagnosis (offline, no new simulation): where the frozen expert loses objects, by size set and shape.

Reads the Step 27 traces (output/vla/q27/<arm>_*_trace.npz + json). Simulator positions are used for scoring only.
Stages per request (target object): reached (grasp point < 4 cm), closed near (gripper command closing while the grasp
point is < 5 cm), lifted (> 3 cm above its start), carried (lifted while in the hand), dropped in transport (back near
its start height away from the hand before any placement), placed, and after placement: still on the plate upright /
tipped / off the plate, and whether the object moved > 2 cm horizontally while the hand was withdrawing (hand < 10 cm,
gripper opening).
"""
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
arm = sys.argv[1] if len(sys.argv) > 1 else "look"
spec = json.loads((ROOT / "output/deploy/v17b5400/deploy_spec.json").read_text())
PLATE_T = 2 * spec["scene"]["plate_half"][2]
SIZE = {0.058: "54x58", 0.070: "46x70", 0.046: "64x46", 0.052: "58x52"}
C = defaultdict(Counter)
for f in sorted(glob.glob(str(ROOT / f"output/vla/q27/{arm}_107*_r?.json"))):
  tf = f.replace(".json", "_trace.npz")
  if not Path(tf).exists():
    continue
  j = json.loads(Path(f).read_text()); z = np.load(tf)
  ow, dg, gc, car = z["obj_w"], z["d_g"], z["gc"], z["carried"]
  for i, e in enumerate(j["episodes"]):
    if j["summary"]["look"][i]["final"] == "abstain":
      continue
    t = e["target"]; kind = e["objects"][t]["kind"]; h = e["objects"][t]["dims"][-1]
    key = f"{SIZE.get(round(h, 3), '?')} {kind}"
    c = C[key]; c["n"] += 1
    p = ow[:, i, t]; z0 = p[0, 2]; dz = p[:, 2] - z0
    reached = dg[:, i].min() < 0.04
    closed = bool(((gc[:, i] > -0.5) & (dg[:, i] < 0.05)).any())
    lifted = bool((dz > 0.03).any())
    carried = bool(car[-1, i])
    c["reached"] += reached; c["closed_near"] += closed; c["lifted"] += lifted; c["carried"] += carried
    if reached and not closed:
      c["reached_no_close"] += 1
    if closed and not lifted:
      c["closed_no_lift"] += 1
    if carried and not e["placed_ever"]:
      c["carried_not_placed"] += 1
      t_lift = int(np.argmax(dz > 0.03))
      back = np.where((np.arange(len(dz)) > t_lift) & (dz < 0.01) & (dg[:, i] > 0.08))[0]
      c["dropped_in_transport"] += len(back) > 0
    if e["placed_ever"]:
      c["placed"] += 1
      if not e["success"]:
        c["placed_lost"] += 1
        fz = dz[-1]
        if abs(fz - PLATE_T) < 0.006:
          c["lost_upright_on_plate_height"] += 1
        elif PLATE_T - 0.02 < fz < PLATE_T - 0.006:
          c["lost_tipped_on_plate"] += 1
        elif abs(fz) < 0.006:
          c["lost_back_on_table"] += 1
        elif fz < -0.05:
          c["lost_off_table"] += 1
        else:
          c["lost_other_height"] += 1
    c["kept"] += e["success"]
keys = ["n", "reached", "reached_no_close", "closed_near", "closed_no_lift", "lifted", "carried", "carried_not_placed",
        "dropped_in_transport", "placed", "placed_lost", "lost_upright_on_plate_height", "lost_tipped_on_plate",
        "lost_back_on_table", "lost_off_table", "lost_other_height", "kept"]
print(f"arm {arm} (Step 27 traces; abstained requests excluded); plate thickness {PLATE_T * 1000:.0f} mm")
print("| stage | " + " | ".join(sorted(C)) + " |")
print("|---|" + "---|" * len(C))
for k in keys:
  print(f"| {k} | " + " | ".join(str(int(C[g][k])) for g in sorted(C)) + " |")
