"""Step 35A (offline, CPU): selection loss with selection and evaluation on disjoint layouts (post hoc, conservative).

The registered regret (analyze_q35a.py) picks and scores on the same layouts, so the "best condition" in the scoring engine
is an upward-biased maximum and the regret is > 0 even when all conditions are equal. Here each bootstrap replicate
resamples layouts, splits them at random into a selection half and an evaluation half, picks the best condition in each
engine on the selection half, and scores both picks in the target engine on the evaluation half:
  loss_in_IS = IS_eval[pick by IS] - IS_eval[pick by MJ]  (what following MuJoCo costs in Isaac), and the reverse.
Unbiased for "follow the other engine vs follow the target engine" under the same selection noise; it can be negative.

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q35a_xfit.py [--boot 2000] [--out output/vla/q35/report_a/xfit.md]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--out", default=str(ROOT / "output/vla/q35/report_a/xfit.md"))
ap.add_argument("--adir", default=str(ROOT / "output/vla/q35/a"))
args = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q34 as Q4  # noqa: E402
sys.argv = _argv

E = Path(args.adir)
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
CONDS = ["base", "c07", "c13", "o07", "o13", "b07", "b13"]
OUTC = ("stable", "kept", "topple")
RNG = np.random.default_rng(3502)
N = 128


def main():
  P = {}  # P[e][k]: (C, O, N) per-layout rate over runs
  for e in ("mj", "is"):
    for k in OUTC:
      P.setdefault(e, {})[k] = np.zeros((len(CONDS), len(OBJS), N))
    for i, c in enumerate(CONDS):
      for j, obj in enumerate(OBJS):
        plate_xy = np.load(E / f"mj_base_{obj}_s4_r1_init.npz")["init_plate_pos"][:, :2]
        acc = {k: [] for k in OUTC}
        for r in (1, 2, 3):
          o, _ = Q4.outcomes(E / f"{e}_{c}_{obj}_s4_r{r}_trace.npz", e, plate_xy)
          for k in OUTC:
            acc[k].append(o[k].astype(float))
        for k in OUTC:
          P[e][k][i, j] = np.mean(acc[k], 0)
  L = ["# Step 35A: selection loss with disjoint selection and evaluation layouts (post hoc)", "",
       f"{args.boot} replicates: resample 128 layouts, split 64/64 at random, pick on one half, score on the other. "
       "Loss = target engine's own pick minus the other engine's pick, both scored in the target engine; pp, 95% interval.",
       "", "| outcome | scope | loss in Isaac when following MuJoCo | loss in MuJoCo when following Isaac | MuJoCo picks (top 3) | Isaac picks (top 3) |",
       "|---|---|---|---|---|---|"]
  S = {}
  for k in OUTC:
    sign = -1.0 if k == "topple" else 1.0
    for scope in OBJS + ["pooled"]:
      js = list(range(len(OBJS))) if scope == "pooled" else [OBJS.index(scope)]
      M = {e: sign * P[e][k][:, js].mean(1) for e in ("mj", "is")}  # (C, N)
      li, lm, pm_, pi_ = [], [], [], []
      for _ in range(args.boot):
        b = RNG.integers(0, N, N)
        perm = RNG.permutation(N)
        sa, ev = b[perm[: N // 2]], b[perm[N // 2:]]
        pk_m = int(np.argmax(M["mj"][:, sa].mean(1)))
        pk_i = int(np.argmax(M["is"][:, sa].mean(1)))
        li.append(M["is"][pk_i, ev].mean() - M["is"][pk_m, ev].mean())
        lm.append(M["mj"][pk_m, ev].mean() - M["mj"][pk_i, ev].mean())
        pm_.append(pk_m)
        pi_.append(pk_i)
      li, lm = np.array(li), np.array(lm)
      top = lambda p: ", ".join(f"{CONDS[c]} {100 * n / len(p):.0f}%" for c, n in  # noqa: E731
                                sorted(zip(*np.unique(p, return_counts=True)), key=lambda x: -x[1])[:3])
      S[f"{k}/{scope}"] = dict(loss_is=float(li.mean()), loss_is_ci=[float(np.percentile(li, 2.5)), float(np.percentile(li, 97.5))],
                               loss_mj=float(lm.mean()), loss_mj_ci=[float(np.percentile(lm, 2.5)), float(np.percentile(lm, 97.5))])
      L.append(f"| {k} | {scope} | {100 * li.mean():+.1f} [{100 * np.percentile(li, 2.5):+.1f}, {100 * np.percentile(li, 97.5):+.1f}] | "
               f"{100 * lm.mean():+.1f} [{100 * np.percentile(lm, 2.5):+.1f}, {100 * np.percentile(lm, 97.5):+.1f}] | {top(pm_)} | {top(pi_)} |")
  Path(args.out).write_text("\n".join(L) + "\n")
  Path(args.out).with_suffix(".json").write_text(json.dumps(S, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
