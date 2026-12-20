"""Step 34C outcome test (offline, CPU): does a settled standing start reduce per-trial cross-engine disagreement?

Compares, on the same seed-1 layouts (cyl 46x70, cyl 54x58; v17b 5400):
  unsettled  MuJoCo b5 (output/vla/q34/b) vs Isaac (Step 33 repeats), as in 34B
  settled    MuJoCo b5 + --presettle 0.5 vs Isaac --presettle 0.5 --start_arm_from_encoder (output/vla/q34/settle)
Labels: offline simulator state only (Step 34B definitions). Usage: .venv/bin/python -B scripts/vla/q24/analyze_q34c.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q34 as Q4  # noqa: E402
sys.argv = _argv

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "output/vla/q34/settle"
OUT = ROOT / "output/vla/q34/report_c"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(3403)


def load(fs, eng, plate_xy):
  Y = {k: [] for k in Q4.OUTC}
  for f in fs:
    o, _ = Q4.outcomes(f, eng, plate_xy)
    for k in Q4.OUTC:
      Y[k].append(o[k])
  return {k: np.stack(v).astype(float) for k, v in Y.items()}


def main():
  L = ["# Step 34C: settled standing start vs the usual start (per-trial cross-engine disagreement)", "",
       "Excess = cross-engine run-pair disagreement minus mean within-engine disagreement, pp, 95% layout bootstrap. "
       "Unsettled uses all available runs (MuJoCo b5 10, Isaac 10); settled uses 3 + 3. The estimator is unbiased in "
       "the number of runs; fewer runs only widen the interval.", ""]
  R = {}
  for T in ("cyl46x70", "cyl54x58"):
    plate = np.load(ROOT / f"output/vla/q31b2/runs/mj_v17b_{T}_s1_init.npz")["init_plate_pos"][:, :2]
    fm = [S / f"mj_settle_v17b_{T}_s1_r{r}_trace.npz" for r in (1, 2, 3)]
    fi = [S / f"is_settle_v17b_{T}_s1_r{r}_trace.npz" for r in (1, 2, 3)]
    if not all(f.exists() for f in fm + fi):
      L.append(f"- {T}: settled runs incomplete")
      continue
    ys = {"mj": load(fm, "mj", plate), "is": load(fi, "is", plate)}
    yu = {"mj": load(Q4.files("mj_b5", T), "mj", plate), "is": load(Q4.files("is", T), "is", plate)}
    L += [f"## {T}", "", "| outcome | unsettled rate MJ / IS | settled rate MJ / IS | unsettled excess | settled excess | "
          "settled minus unsettled |", "|---|---|---|---|---|---|"]
    for k in Q4.OUTC:
      eu, xu = Q4.excess_ci(yu["mj"][k].mean(0), yu["is"][k].mean(0), yu["mj"][k].shape[0], yu["is"][k].shape[0], 2000)
      es, xs = Q4.excess_ci(ys["mj"][k].mean(0), ys["is"][k].mean(0), 3, 3, 2000)
      d = xs - xu
      bs = np.array([d[RNG.integers(0, 128, 128)].mean() for _ in range(2000)])
      R[f"{T}/{k}"] = dict(unsettled=eu, settled=es, delta=float(d.mean()), delta_ci=[float(np.percentile(bs, 2.5)),
                                                                                       float(np.percentile(bs, 97.5))])
      f_ = lambda e: f"{100 * e['excess']:+.1f} [{100 * e['lo']:+.1f}, {100 * e['hi']:+.1f}]"  # noqa: E731
      L.append(f"| {k} | {100 * yu['mj'][k].mean():.1f} / {100 * yu['is'][k].mean():.1f} | {100 * ys['mj'][k].mean():.1f} / "
               f"{100 * ys['is'][k].mean():.1f} | {f_(eu)} | {f_(es)} | {100 * d.mean():+.1f} [{100 * np.percentile(bs, 2.5):+.1f}, "
               f"{100 * np.percentile(bs, 97.5):+.1f}] |")
    L.append("")
  (OUT / "report.md").write_text("\n".join(L) + "\n")
  (OUT / "summary.json").write_text(json.dumps(R, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
