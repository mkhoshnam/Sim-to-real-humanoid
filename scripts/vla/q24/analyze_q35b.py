"""Step 35B (offline, CPU): open-loop replay, closing rate x engine. Registered protocol: NOTES.md #step35b.

Sources M (MuJoCo) / I (Isaac): the 35A base run-1 actions per object (seed 4). Closing rate c07 / base / c13, both
engines, 2 runs. Outcomes: lift_hold (>= 3 cm for >= 100 ms; primary), lift3, topple (tilt > 45 deg before the 3 cm rise),
stable, kept. C_close = (c13 - c07)_MuJoCo - (c13 - c07)_Isaac; paired bootstrap over layouts (pooled source: the same
layout index in both sources).
B3: wrist (tips[..., 3]) gap between engines under identical commands, run 1, median over envs alive in both.
Validity: commanded hand targets of the two engines for the same source and rate.

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q35b.py [--boot 2000] [--out output/vla/q35/report_b]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "output/vla/q35/report_b"))
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q34 as Q4  # noqa: E402
import analyze_q35a as A5  # noqa: E402
import analyze_q31b2 as A  # noqa: E402
sys.argv = _argv

E = ROOT / "output/vla/q35/b"
INIT = ROOT / "output/vla/q35/a"
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
SRCS = ["M", "I"]
CONDS = ["c07", "base", "c13"]
ENGS = ["mj", "is"]
OUTC = ("lift_hold", "lift3", "topple", "stable", "kept")
RNG = np.random.default_rng(3504)
N = 128


def ci(x):
  return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def main():
  OUT = Path(args.out)
  OUT.mkdir(parents=True, exist_ok=True)
  Y, missing, gap, tgt = {}, [], {}, {}
  for s in SRCS:
    for c in CONDS:
      for obj in OBJS:
        plate_xy = np.load(INIT / f"mj_base_{obj}_s4_r1_init.npz")["init_plate_pos"][:, :2]
        D = {}
        for e in ENGS:
          rows = {k: [] for k in OUTC}
          for r in (1, 2):
            f = E / f"{e}_{s}{c}_{obj}_s4_r{r}_trace.npz"
            if not f.exists():
              missing.append(f.name)
              continue
            o, d = Q4.outcomes(f, e, plate_xy)
            o["lift3"], o["lift_hold"] = A5.lift_labels(d)
            for k in OUTC:
              rows[k].append(o[k].astype(float))
            if r == 1:
              D[e] = d
          if rows["lift_hold"]:
            Y.setdefault(e, {}).setdefault(s, {}).setdefault(c, {})[obj] = {k: np.mean(v, 0) for k, v in rows.items()}
        if len(D) == 2:
          both = D["mj"]["alive"] & D["is"]["alive"]
          w = np.linalg.norm(D["mj"]["tips"][..., 3, :] - D["is"]["tips"][..., 3, :], axis=-1)
          gap[f"{s}/{c}/{obj}"] = {f"{t_}s": float(np.median(w[int(t_ / A.DT)][both[int(t_ / A.DT)]]))
                                   for t_ in (0.1, 0.5, 1.0, 2.0)}
          k_ = 50
          tgt[f"{s}/{c}/{obj}"] = float(np.abs(D["mj"]["hand_tgt"][:k_] - D["is"]["hand_tgt"][:k_])[both[:k_]].max())
  B = RNG.integers(0, N, (args.boot, N))
  f_ = lambda v, cc: f"{100 * v:+.1f} [{100 * cc[0]:+.1f}, {100 * cc[1]:+.1f}]"  # noqa: E731
  S = {"missing": missing, "wrist_gap_m": gap, "hand_tgt_maxdiff_first1s": tgt, "rates": {}, "contrasts": {}, "hypotheses": {}}
  L = ["# Step 35B: open-loop replay, closing rate x engine", "",
       "Registered protocol: NOTES.md #step35b. Replayed actions = 35A base run 1 per object (source M = MuJoCo, I = Isaac), "
       "seed 4, closing rate x0.7 / 1.0 / 1.3, 2 runs. pp; pooled = equal-weight mean of four objects; 95% paired "
       "bootstrap over layouts.", "", f"Missing traces: {len(missing)}. Largest commanded hand-target difference between "
       f"engines in the first 1 s (same source and rate): {max(tgt.values()) if tgt else 'n/a'} rad.", ""]
  L += ["## B3: wrist gap between engines under identical commands (run 1, median cm)", "",
        "| source | rate | " + " | ".join(f"{o} 0.1 / 0.5 / 1 / 2 s" for o in OBJS) + " |", "|---|---|" + "---|" * len(OBJS)]
  for s in SRCS:
    for c in CONDS:
      cells = []
      for o in OBJS:
        g = gap.get(f"{s}/{c}/{o}")
        cells.append(" / ".join(f"{100 * g[k]:.1f}" for k in ("0.1s", "0.5s", "1.0s", "2.0s")) if g else "n/a")
      L.append(f"| {s} | {c} | " + " | ".join(cells) + " |")
  L.append("")

  def P(e, s, c, o, k):
    return Y[e][s][c][o][k]

  for k in OUTC:
    L += [f"## {k}", "", "Rates %, pooled over objects (MJ / IS):", "", "| source | c07 | base | c13 |", "|---|---|---|---|"]
    for s in SRCS:
      cells = []
      for c in CONDS:
        pm = np.mean([P("mj", s, c, o, k).mean() for o in OBJS])
        pi = np.mean([P("is", s, c, o, k).mean() for o in OBJS])
        S["rates"][f"{k}/{s}/{c}"] = {"mj": float(pm), "is": float(pi)}
        cells.append(f"{100 * pm:.1f} / {100 * pi:.1f}")
      L.append(f"| {s} | " + " | ".join(cells) + " |")
    L += ["", "Closing contrast c13 - c07, pp:", "", "| source | object | MuJoCo | Isaac | MuJoCo minus Isaac |", "|---|---|---|---|---|"]
    for s in SRCS + ["both"]:
      ss = SRCS if s == "both" else [s]
      for o in OBJS + ["pooled"]:
        objs = OBJS if o == "pooled" else [o]
        dm = np.mean([P("mj", x, "c13", y, k) - P("mj", x, "c07", y, k) for x in ss for y in objs], 0)
        di = np.mean([P("is", x, "c13", y, k) - P("is", x, "c07", y, k) for x in ss for y in objs], 0)
        bm, bi = dm[B].mean(1), di[B].mean(1)
        r = dict(mj=float(dm.mean()), mj_ci=ci(bm), is_=float(di.mean()), is_ci=ci(bi), diff=float(dm.mean() - di.mean()),
                 diff_ci=ci(bm - bi))
        S["contrasts"][f"{k}/{s}/{o}"] = r
        if o == "pooled" or s == "both":
          L.append(f"| {s} | {o} | {f_(r['mj'], r['mj_ci'])} | {f_(r['is_'], r['is_ci'])} | {f_(r['diff'], r['diff_ci'])} |")
    L.append("")
  rb = S["contrasts"]["lift_hold/both/pooled"]
  S["hypotheses"]["B1"] = dict(C_close=rb["diff"], ci=rb["diff_ci"], **{"pass": bool(rb["diff"] <= -0.05 and rb["diff_ci"][1] < 0)})
  S["hypotheses"]["B2"] = {**{f"C_close_{s}": S["contrasts"][f"lift_hold/{s}/pooled"]["diff"] for s in SRCS},
                           **{f"ci_{s}": S["contrasts"][f"lift_hold/{s}/pooled"]["diff_ci"] for s in SRCS},
                           "pass": bool(all(S["contrasts"][f"lift_hold/{s}/pooled"]["diff_ci"][1] < 0 for s in SRCS))}
  L += ["## Registered hypotheses (sustained lift, pooled)", ""]
  for h, v in S["hypotheses"].items():
    det = ", ".join(f"{kk} {100 * vv:+.1f}" if isinstance(vv, float) else f"{kk} [{100 * vv[0]:+.1f}, {100 * vv[1]:+.1f}]"
                    for kk, vv in v.items() if kk != "pass")
    L.append(f"- {h}: {'PASS' if v['pass'] else 'not confirmed'} — {det}")
  (OUT / "report.md").write_text("\n".join(L) + "\n")
  (OUT / "summary.json").write_text(json.dumps(S, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
