"""Choose the acceptance thresholds of gauge2 from stored development readings (no re-reading of images).

  uv run python scripts/inspect/tune_gates.py output/inspect/results/gauge2_{mujoco,isaac}_hdev.json
"""

from __future__ import annotations

import itertools
import json
import sys

import numpy as np

GRID = {"min_radius_px": (22, 25, 30), "max_view_deg": (55, 60, 65), "min_needle": (0.25, 0.3, 0.35, 0.45),
        "min_margin": (0.08, 0.12, 0.16), "max_glare": (0.02, 0.04, 0.08), "max_split_deg": (2.0, 3.0, 4.0),
        "min_ticks": (8, 10, 12)}


def main():
  recs = [r for f in sys.argv[1:] for r in json.load(open(f))]
  # the views the robot would look at, in order: first, then the sideways leans
  seqs = [[r["first"], *r["side"]] if r["first"] else [] for r in recs]
  width = max(len(s) for s in seqs)
  keys = ("radius_px", "view_deg", "needle", "margin", "glare", "split_deg", "ticks", "err")
  A = {k: np.full((len(seqs), width), np.nan) for k in keys}
  for i, s in enumerate(seqs):
    for j, r in enumerate(s):
      if r:
        for k in keys:
          A[k][i, j] = abs(r[k]) if k in ("split_deg", "err") else r[k]
  rows = []
  for combo in itertools.product(*GRID.values()):
    g = dict(zip(GRID, combo))
    ok = ((A["radius_px"] >= g["min_radius_px"]) & (A["view_deg"] <= g["max_view_deg"])
          & (A["needle"] >= g["min_needle"]) & (A["margin"] >= g["min_margin"]) & (A["glare"] <= g["max_glare"])
          & (A["split_deg"] <= g["max_split_deg"]) & (A["ticks"] >= g["min_ticks"]))
    any_ = ok.any(1)
    err = A["err"][np.arange(len(seqs)), ok.argmax(1)]
    wrong = int((any_ & (err > 0.02)).sum())
    rows.append((int(any_.sum()), wrong, combo))
  n = len(seqs)
  print(f"{n} scenes; thresholds: {list(GRID)}")
  for limit in (0.0, 0.0025, 0.005, 0.01):
    best = max((r for r in rows if r[1] <= limit * max(r[0], 1)), key=lambda r: (r[0], -r[1]), default=None)
    if best:
      print(f"wrong <= {100 * limit:.2f}% of readings: reads {100 * best[0] / n:.1f}% ({best[1]} wrong of {best[0]})",
            dict(zip(GRID, best[2])))


if __name__ == "__main__":
  main()
