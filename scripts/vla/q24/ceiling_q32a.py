"""Step 32A part 3 (offline, CPU): how predictable is a grasp outcome at all, from the moment of closing?

MuJoCo Warp is not bitwise repeatable: runs from the SAME start state follow identical trajectories until the hand
touches the object and then may diverge. With R same-start runs per layout, the per-layout outcome rate p_e is what an
ideal predictor could know from everything before the divergence. Its AUC is the ceiling for any early-warning
predictor that decides before the runs diverge (offline measurement; simulator state used for labels only).

Runs: output/vla/q32a/reps/mj_v17b_<obj>_s1_r{1..8}_trace.npz + output/vla/q31b2/runs/{,rep/}mj_v17b_<obj>_s1_trace.npz.
Usage: .venv/bin/python -B scripts/vla/q24/ceiling_q32a.py [--out output/vla/q32a/ceiling]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze_q31b2 as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "output/vla/q32a/ceiling"))
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]


def auc_scores(s, y):
  y = np.asarray(y, bool)
  if y.all() or (~y).all():
    return float("nan")
  r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.0
  # average ranks for ties
  _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
  sums = np.bincount(inv, weights=r)
  r = (sums / cnt)[inv]
  return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def main():
  L = ["# Step 32A · Outcome randomness after contact: the ceiling for early prediction (MuJoCo, v17b, same starts)", "",
       "R same-start runs per layout. 'deterministic' = all R runs agree. Ceiling AUC: score each run by the outcome rate "
       "of the OTHER R−1 runs of the same layout (leave-one-run-out; an unbiased estimate of what an ideal predictor that "
       "decides before the runs diverge can reach). Plug-in = score by the rate over all R runs (optimistic).", "",
       "| object | outcome | R | layouts | base rate | deterministic layouts | ceiling AUC (leave-one-out) | plug-in AUC | "
       "first divergence (median s after first contact) |", "|---|---|---|---|---|---|---|---|---|"]
  res = {}
  for obj in OBJS:
    files = [ROOT / f"output/vla/q31b2/runs/mj_v17b_{obj}_s1_trace.npz",
             ROOT / f"output/vla/q31b2/runs/rep/mj_v17b_{obj}_s1_trace.npz"] + \
            [ROOT / f"output/vla/q32a/reps/mj_v17b_{obj}_s1_r{r}_trace.npz" for r in range(1, 9)]
    files = [f for f in files if f.exists()]
    if len(files) < 3:
      continue
    outs = {"kept": [], "lifted": [], "toppled": []}
    wr, als = [], []
    first_c = None
    for f in files:
      d = A.load(f, "mj")
      rows = A.per_env(d)
      outs["kept"].append(d["kept"].astype(bool))
      outs["lifted"].append(np.array([r["lifted"] for r in rows]))
      outs["toppled"].append(np.array([r["tip_pre_lift"] for r in rows]))
      wr.append(d["tips"][:, :, 3])
      als.append(d["alive"])
      if first_c is None:
        first_c = np.array([r["t_contact"] if r["t_contact"] is not None else np.nan for r in rows])
    W = np.stack(wr)  # R, T, N, 3
    gap = np.linalg.norm(W - W[0:1], axis=-1).max(0) * np.stack(als).all(0)  # T, N: max wrist gap, all runs alive
    div = np.array([np.argmax(gap[:, e] > 0.001) if (gap[:, e] > 0.001).any() else -1 for e in range(gap.shape[1])])
    dv = (div * A.DT - first_c)
    dmed = float(np.nanmedian(dv[div >= 0]))
    for name, ys in outs.items():
      Y = np.stack(ys).astype(float)  # R, N
      R_, N = Y.shape
      p = Y.mean(0)
      det = int(((p == 0) | (p == 1)).sum())
      loo_s = ((Y.sum(0)[None] - Y) / (R_ - 1)).ravel()
      loo = auc_scores(loo_s, Y.ravel().astype(bool))
      plug = auc_scores(np.repeat(p[None], R_, 0).ravel(), Y.ravel().astype(bool))
      res[f"{obj}|{name}"] = dict(R=R_, N=N, base=float(Y.mean()), deterministic=det, loo=loo, plugin=plug,
                                  diverge_after_contact_s=dmed)
      L.append(f"| {obj} | {name} | {R_} | {N} | {Y.mean():.2f} | {det}/{N} | {loo:.2f} | {plug:.2f} | {dmed:.2f} |")
  (OUT / "report.md").write_text("\n".join(L))
  (OUT / "summary.json").write_text(json.dumps(res, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
