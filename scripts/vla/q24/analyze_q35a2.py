"""Step 35A2 (offline, CPU): held-out decision test. Registered protocol: NOTES.md #step35a2.

Fresh layout seeds 5 and 6, frozen v17b 5400, 4 objects, conditions base / o07 (MuJoCo's 35A pick) / c13 (Isaac's 35A
pick), 3 runs per condition and engine. Outcomes: stable (primary), kept, lift_hold (>= 3 cm for >= 100 ms).
Pooled = equal-weight mean over objects, layouts of both seeds concatenated (256 per object); 95% paired bootstrap over
layouts stratified by seed.

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q35a2.py [--boot 2000] [--out output/vla/q35/report_a2]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "output/vla/q35/report_a2"))
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--adir", default=str(ROOT / "output/vla/q35/a2"))
args = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q34 as Q4  # noqa: E402
import analyze_q35a as A5  # noqa: E402  (lift_labels)
sys.argv = _argv

E = Path(args.adir)
SEEDS = (5, 6)
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
CONDS = ["base", "o07", "c13"]
ENGS = ["mj", "is"]
OUTC = ("stable", "kept", "lift_hold")
RNG = np.random.default_rng(3503)
N = 128


def ci(x):
  return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def main():
  OUT = Path(args.out)
  OUT.mkdir(parents=True, exist_ok=True)
  check, missing = {}, []
  for sd in SEEDS:
    for obj in OBJS:
      ref = np.load(E / f"mj_base_{obj}_s{sd}_r1_init.npz")
      for c in CONDS[1:]:
        d = np.load(E / f"mj_{c}_{obj}_s{sd}_r1_init.npz")
        check[f"s{sd}/{c}/{obj}"] = max(float(np.abs(d[k] - ref[k]).max()) for k in ref.files)
  # P[e][c][obj][k]: (256,) per-layout rate over runs, seed 5 then seed 6
  P = {}
  for e in ENGS:
    for c in CONDS:
      for obj in OBJS:
        parts = {k: [] for k in OUTC}
        for sd in SEEDS:
          plate_xy = np.load(E / f"mj_base_{obj}_s{sd}_r1_init.npz")["init_plate_pos"][:, :2]
          rows = {k: [] for k in OUTC}
          for r in (1, 2, 3):
            f = E / f"{e}_{c}_{obj}_s{sd}_r{r}_trace.npz"
            if not f.exists():
              missing.append(f.name)
              continue
            o, d = Q4.outcomes(f, e, plate_xy)
            o["lift3"], o["lift_hold"] = A5.lift_labels(d)
            for k in OUTC:
              rows[k].append(o[k].astype(float))
          for k in OUTC:
            parts[k].append(np.mean(rows[k], 0))
        P.setdefault(e, {}).setdefault(c, {})[obj] = {k: np.concatenate(v) for k, v in parts.items()}
  B = np.concatenate([RNG.integers(0, N, (args.boot, N)), N + RNG.integers(0, N, (args.boot, N))], 1)
  f_ = lambda v, cc: f"{100 * v:+.1f} [{100 * cc[0]:+.1f}, {100 * cc[1]:+.1f}]"  # noqa: E731
  S = {"layout_check": check, "missing": missing, "rates": {}, "contrasts": {}, "hypotheses": {}}
  L = ["# Step 35A2: held-out decision test (MuJoCo's pick o07 vs Isaac's pick c13)", "",
       "Registered protocol: NOTES.md #step35a2. Fresh layout seeds 5 and 6 (256 layouts per object), frozen v17b 5400, "
       "3 runs per condition and engine. Offline labels only. pp; pooled = equal-weight mean of four objects; 95% paired "
       "bootstrap over layouts, stratified by seed.", "",
       f"Layout check (max abs difference of start files): {max(check.values())}. Missing traces: {len(missing)}.", ""]
  for k in OUTC:
    L += [f"## {k}", "", "Rates %:", "", "| condition | " + " | ".join(f"{o} MJ / IS" for o in OBJS) + " | pooled MJ / IS |",
          "|---|" + "---|" * (len(OBJS) + 1)]
    for c in CONDS:
      cells = [f"{100 * P['mj'][c][o][k].mean():.1f} / {100 * P['is'][c][o][k].mean():.1f}" for o in OBJS]
      pm = np.mean([P["mj"][c][o][k].mean() for o in OBJS])
      pi = np.mean([P["is"][c][o][k].mean() for o in OBJS])
      S["rates"][f"{k}/{c}"] = {"mj": float(pm), "is": float(pi)}
      L.append(f"| {c} | " + " | ".join(cells) + f" | {100 * pm:.1f} / {100 * pi:.1f} |")
    L += ["", "Contrasts, pp (per engine; scope = object, seed or pooled):", "",
          "| contrast | scope | MuJoCo | Isaac |", "|---|---|---|---|"]
    for ca, cb in (("c13", "o07"), ("o07", "base"), ("c13", "base")):
      scopes = [(o, [o], slice(None)) for o in OBJS] + [(f"seed {sd}", OBJS, slice(i * N, (i + 1) * N))
                                                       for i, sd in enumerate(SEEDS)] + [("pooled", OBJS, slice(None))]
      for name, objs, sl in scopes:
        dm = np.mean([P["mj"][ca][x][k] - P["mj"][cb][x][k] for x in objs], 0)
        di = np.mean([P["is"][ca][x][k] - P["is"][cb][x][k] for x in objs], 0)
        if name.startswith("seed"):
          bb = RNG.integers(0, N, (args.boot, N))
          bm, bi = dm[sl][bb].mean(1), di[sl][bb].mean(1)
          vm, vi = dm[sl].mean(), di[sl].mean()
        else:
          bm, bi = dm[B].mean(1), di[B].mean(1)
          vm, vi = dm.mean(), di.mean()
        r = dict(mj=float(vm), mj_ci=ci(bm), is_=float(vi), is_ci=ci(bi))
        S["contrasts"][f"{k}/{ca}-{cb}/{name}"] = r
        L.append(f"| {ca} - {cb} | {name} | {f_(r['mj'], r['mj_ci'])} | {f_(r['is_'], r['is_ci'])} |")
    L.append("")
  r = S["contrasts"]["stable/c13-o07/pooled"]
  d1 = r["is_ci"][0] > 0
  d2 = -r["mj_ci"][1] > 0  # MuJoCo o07 - c13 = -(c13 - o07)
  S["hypotheses"] = {
    "D1": dict(isaac_c13_minus_o07=r["is_"], ci=r["is_ci"], **{"pass": bool(d1)}),
    "D2": dict(mujoco_o07_minus_c13=-r["mj"], ci=[-r["mj_ci"][1], -r["mj_ci"][0]], **{"pass": bool(d2)}),
    "D3": {"pass": bool(d1 and d2)},
    "D4": dict(isaac_c13_minus_o07=r["is_"], ci=r["is_ci"], **{"pass": bool(r["is_"] >= 0.05 and d1)})}
  L += ["## Registered hypotheses (stable finish, pooled)", ""]
  for h, v in S["hypotheses"].items():
    det = ", ".join(f"{kk} {100 * vv:+.1f}" if isinstance(vv, float) else f"{kk} [{100 * vv[0]:+.1f}, {100 * vv[1]:+.1f}]"
                    for kk, vv in v.items() if kk != "pass")
    L.append(f"- {h}: {'PASS' if v['pass'] else 'not confirmed'}" + (f" — {det}" if det else ""))
  (OUT / "report.md").write_text("\n".join(L) + "\n")
  (OUT / "summary.json").write_text(json.dumps(S, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
