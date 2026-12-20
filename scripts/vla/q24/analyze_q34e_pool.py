"""Step 34E + 34E2 (offline, CPU): descriptive pooled view of layout seeds 2 and 3 (256 layouts per object).

Not a registered test: the registered tests are per seed (NOTES.md #step34ce, #step34e2). Same labels, conditions and
effect definitions as analyze_q34e.py; the bootstrap resamples layouts within each seed. Adds the exploratory grip-rate
contrast gr13 minus gr07 per engine (post hoc, after seeing seed 3).

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q34e_pool.py [--boot 2000] [--out output/vla/q34/report_e23]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "output/vla/q34/report_e23"))
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q34 as Q4  # noqa: E402
sys.argv = _argv

SEEDS = {2: ROOT / "output/vla/q34/e", 3: ROOT / "output/vla/q34/e3"}
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
CONDS = ["base", "v19c", "slow", "gr07", "gr13"]
ENGS = ["mj", "is"]
OUTC = ("stable", "topple", "kept")
RNG = np.random.default_rng(3423)
N = 128


def ci(x):
  return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def load():
  # P[e][c][obj][k]: per-layout rate over 3 runs, seeds concatenated (256,)
  P = {}
  for e in ENGS:
    for c in CONDS:
      for obj in OBJS:
        parts = {k: [] for k in OUTC}
        for sd, E in SEEDS.items():
          plate_xy = np.load(E / f"mj_base_{obj}_s{sd}_r1_init.npz")["init_plate_pos"][:, :2]
          rows = {k: [] for k in OUTC}
          for r in (1, 2, 3):
            o, _ = Q4.outcomes(E / f"{e}_{c}_{obj}_s{sd}_r{r}_trace.npz", e, plate_xy)
            for k in OUTC:
              rows[k].append(o[k])
          for k in OUTC:
            parts[k].append(np.stack(rows[k]).astype(float).mean(0))
        P.setdefault(e, {}).setdefault(c, {})[obj] = {k: np.concatenate(v) for k, v in parts.items()}
  return P


def main():
  OUT = Path(args.out)
  OUT.mkdir(parents=True, exist_ok=True)
  P = load()
  B = np.concatenate([RNG.integers(0, N, (args.boot, N)), N + RNG.integers(0, N, (args.boot, N))], 1)  # within seed
  f_ = lambda v, cc: f"{100 * v:+.1f} [{100 * cc[0]:+.1f}, {100 * cc[1]:+.1f}]"  # noqa: E731
  S = {"effects": {}, "grip_contrast": {}, "regret": {}}
  L = ["# Step 34E + 34E2: seeds 2 and 3 pooled (descriptive)", "",
       "256 layouts per object (128 per seed), 3 runs per condition and engine. Not a registered test (those are per "
       "seed). Effects are condition minus base on the same layouts, pp; pooled = equal-weight mean of four objects. "
       "Brackets: 95% bootstrap over layouts within each seed.", ""]
  for k in OUTC:
    L += [f"## {k}", "", "| condition | object | MuJoCo | Isaac | MuJoCo minus Isaac |", "|---|---|---|---|---|"]
    for c in CONDS[1:]:
      for o in OBJS + ["pooled"]:
        objs = OBJS if o == "pooled" else [o]
        dm = np.mean([P["mj"][c][x][k] - P["mj"]["base"][x][k] for x in objs], 0)
        di = np.mean([P["is"][c][x][k] - P["is"]["base"][x][k] for x in objs], 0)
        bm, bi = dm[B].mean(1), di[B].mean(1)
        r = dict(mj=float(dm.mean()), mj_ci=ci(bm), is_=float(di.mean()), is_ci=ci(bi), diff=float(dm.mean() - di.mean()),
                 diff_ci=ci(bm - bi))
        S["effects"][f"{k}/{c}/{o}"] = r
        L.append(f"| {c} | {o} | {f_(r['mj'], r['mj_ci'])} | {f_(r['is_'], r['is_ci'])} | {f_(r['diff'], r['diff_ci'])} |")
    # exploratory: grip-rate contrast gr13 minus gr07
    L += ["", "Exploratory (post hoc): grip-rate contrast gr13 minus gr07, pp:", "",
          "| object | MuJoCo | Isaac | MuJoCo minus Isaac |", "|---|---|---|---|"]
    for o in OBJS + ["pooled"]:
      objs = OBJS if o == "pooled" else [o]
      dm = np.mean([P["mj"]["gr13"][x][k] - P["mj"]["gr07"][x][k] for x in objs], 0)
      di = np.mean([P["is"]["gr13"][x][k] - P["is"]["gr07"][x][k] for x in objs], 0)
      bm, bi = dm[B].mean(1), di[B].mean(1)
      r = dict(mj=float(dm.mean()), mj_ci=ci(bm), is_=float(di.mean()), is_ci=ci(bi), diff=float(dm.mean() - di.mean()),
               diff_ci=ci(bm - bi))
      S["grip_contrast"][f"{k}/{o}"] = r
      L.append(f"| {o} | {f_(r['mj'], r['mj_ci'])} | {f_(r['is_'], r['is_ci'])} | {f_(r['diff'], r['diff_ci'])} |")
    # regret
    sign = -1.0 if k == "topple" else 1.0
    L += ["", "Selection regret, pp:", "", "| scope | picked by MuJoCo | Isaac best | regret in Isaac | picked by Isaac | "
          "MuJoCo best | regret in MuJoCo |", "|---|---|---|---|---|---|---|"]
    for o in OBJS + ["pooled"]:
      objs = OBJS if o == "pooled" else [o]
      M = {e: np.stack([np.mean([P[e][c][x][k] for x in objs], 0) for c in CONDS]) for e in ENGS}

      def reg(m, i):
        vm, vi = sign * m.mean(1), sign * i.mean(1)
        pk = int(np.argmax(vm))
        return pk, int(np.argmax(vi)), float(vi.max() - vi[pk])
      pk_m, best_i, r_i = reg(M["mj"], M["is"])
      pk_i, best_m, r_m = reg(M["is"], M["mj"])
      bri = ci(np.array([reg(M["mj"][:, b], M["is"][:, b])[2] for b in B]))
      brm = ci(np.array([reg(M["is"][:, b], M["mj"][:, b])[2] for b in B]))
      S["regret"][f"{k}/{o}"] = dict(picked_by_mj=CONDS[pk_m], is_best=CONDS[best_i], regret_is=r_i, regret_is_ci=bri,
                                     picked_by_is=CONDS[pk_i], mj_best=CONDS[best_m], regret_mj=r_m, regret_mj_ci=brm)
      L.append(f"| {o} | {CONDS[pk_m]} | {CONDS[best_i]} | {100 * r_i:.1f} [{100 * bri[0]:.1f}, {100 * bri[1]:.1f}] | "
               f"{CONDS[pk_i]} | {CONDS[best_m]} | {100 * r_m:.1f} [{100 * brm[0]:.1f}, {100 * brm[1]:.1f}] |")
    L.append("")
  (OUT / "report.md").write_text("\n".join(L) + "\n")
  (OUT / "summary.json").write_text(json.dumps(S, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
