"""Step 37, exploratory (written after the registered analysis): the self-replay ("home") effect in balanced replay.

Replaying the base commands of an engine in that same engine nearly reproduces the closed-loop base run (Isaac exactly,
MuJoCo up to GPU non-determinism), so in replay any contrast against `base` carries an engine-asymmetric advantage for
base. This script splits replay success by engine and source and reports the contrasts by source.

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q37_selfreplay.py  ->  output/vla/q37/report/selfreplay.md
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q34 as Q4  # noqa: E402
sys.argv = _argv

ROOT = Path(__file__).resolve().parents[3]
Q = ROOT / "output/vla/q37"
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
SEEDS = [9, 10]
CONDS = ["base", "o07", "c13", "slow"]


def rate(f, e, o, sd):
  px = np.load(Q / "full" / f"v17b_mj_base_{o}_s{sd}_r1_init.npz")["init_plate_pos"][:, :2]
  return Q4.outcomes(f, e, px)[0]["stable"].mean()


def main():
  L = ["# Step 37 (exploratory): self-replay effect in balanced replay", "",
       "Stable finish %, pooled over seeds 9+10 and four objects (equal weight). 'own' = the engine replays its own base "
       "commands; 'other' = it replays the other engine's.", "",
       "| policy | engine | full base r1 (the source) | source | " + " | ".join(CONDS) + " |", "|---" * (4 + len(CONDS)) + "|"]
  R = {}
  for p in ["v17b", "v19c"]:
    for e in ["mj", "is"]:
      fb = np.mean([rate(Q / "full" / f"{p}_{e}_base_{o}_s{sd}_r1_trace.npz", e, o, sd) for sd in SEEDS for o in OBJS])
      for s in "MI":
        own = (s == "M") == (e == "mj")
        vals = [np.mean([rate(Q / "replay" / f"{p}_{e}_{s}{c}_{o}_s{sd}_r1_trace.npz", e, o, sd) for sd in SEEDS for o in OBJS])
                for c in CONDS]
        R[(p, e, s)] = dict(zip(CONDS, vals))
        L.append(f"| {p} | {e} | {100 * fb:.1f} | {s} ({'own' if own else 'other'}) | " +
                 " | ".join(f"{100 * v:.1f}" for v in vals) + " |")
  L += ["", "Change minus base under replay, by source (pp):", "",
        "| policy | engine | source | o07 − base | c13 − base | c13 − o07 |", "|---|---|---|---|---|---|"]
  for (p, e, s), v in R.items():
    own = (s == "M") == (e == "mj")
    L.append(f"| {p} | {e} | {s} ({'own' if own else 'other'}) | {100 * (v['o07'] - v['base']):+.1f} | "
             f"{100 * (v['c13'] - v['base']):+.1f} | {100 * (v['c13'] - v['o07']):+.1f} |")
  L += ["", "Reading: a contrast against base is inflated in the engine's own-source replay (base is reproduced, the change "
        "is not). The inflation is larger in Isaac (exact self-replay) than in MuJoCo, so it does not cancel in the balanced "
        "C(replay). c13 − o07 contains no base arm and is free of this effect; slow replays are at the floor (~1%).", ""]
  out = Q / "report" / "selfreplay.md"
  out.write_text("\n".join(L) + "\n")
  print("\n".join(L))


if __name__ == "__main__":
  main()
