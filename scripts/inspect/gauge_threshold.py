"""Choose the learned reader's "not sure" threshold on development scenes only, and store it with the weights.

Rule, fixed before looking: the lowest of the listed confidences that gives no wrong reading in the "two views agree"
method over the development frames that exist; if none does, the one with the fewest wrong readings.

  uv run python scripts/inspect/gauge_threshold.py      (after eval_views.py --reader gauge_net --split hdev)
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

import eval_views as E
from g1pp import gauge_net as GN

ROOT = Path(__file__).resolve().parents[2]
CHOICES = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995)


def main():
  recs = []
  for backend in ("mujoco", "isaac"):
    f = ROOT / f"output/inspect/results/gauge_net_{backend}_hdev.json"
    if f.exists():
      recs += json.loads(f.read_text())
      print("development records:", f.name)
  rows = []
  for t in CHOICES:
    for rec in recs:
      for r in [rec["first"], *rec["repeat"], *rec["second"], *rec["side"]]:
        if r is not None:
          r["ok"] = GN.accept(r, GN.Gates(min_conf=t))
    got = [E.decide(rec)["two views agree"][0] for rec in recs]
    read = [e for e in got if e is not None]
    wrong = sum(abs(e) > E.TOL for e in read)
    rows.append((t, len(read), wrong))
    print(f"confidence >= {t}: {len(read)} of {len(recs)} read, {wrong} wrong")
  best = min(rows, key=lambda x: (x[2], x[0]))
  ck = torch.load(GN.WEIGHTS, map_location="cpu", weights_only=False)
  ck["min_conf"] = best[0]
  torch.save(ck, GN.WEIGHTS)
  print(f"chosen: {best[0]} ({best[1]} read, {best[2]} wrong on development scenes)")


if __name__ == "__main__":
  main()
