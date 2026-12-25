"""Merge the parts written by rounds.sh and summarise.

  uv run python scripts/inspect/merge_rounds.py <name>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "output/inspect/rounds"


def summarise(res: list) -> str:
  n = len(res)
  err = [abs(r["err"]) for r in res if r["err"] is not None]
  s = (f"{n} rounds: gauge found {sum(r['found'] for r in res)}, read {len(err)} ({sum(e > 0.02 for e in err)} wrong, "
       f"median error {100 * float(np.median(err)) if err else float('nan'):.2f} % of scale), fell "
       f"{sum(r['fell'] for r in res)}, median time {np.median([r['time_s'] for r in res]):.0f} s of robot time, "
       f"closest pelvis-panel {min(r['min_gap'] for r in res):.2f} m")
  pr = [r for r in res if "pressed" in r]
  if pr:
    s += (f"; button pressed {sum(r['pressed'] for r in pr)} of {n}, lamp confirmed by camera "
          f"{sum(bool(r.get('press', {}).get('lamp_seen')) for r in pr)}, false confirmations "
          f"{sum(bool(r.get('press', {}).get('lamp_seen')) and not r['pressed'] for r in pr)}")
  return s


def main():
  name = sys.argv[1]
  parts = sorted(OUT.glob(f"{name}.part*.json"))
  res, ckpt = [], None
  for p in parts:
    d = json.loads(p.read_text())
    res += d["episodes"]
    ckpt = d["checkpoint"]
  res.sort(key=lambda r: r["seed"])
  text = summarise(res)
  (OUT / f"{name}.json").write_text(json.dumps({"checkpoint": ckpt, "summary": text, "episodes": res}, indent=1))
  for p in parts:
    p.unlink()
  print(text)


if __name__ == "__main__":
  main()
