"""Step 34E (offline, CPU): do MuJoCo and Isaac agree on which change helps? Registered protocol: NOTES.md #step34ce.

Fresh layouts (seed 2), 4 objects, conditions base / v19c / slow / gr07 / gr13, 3 runs per condition and engine.
Outcomes (offline simulator state only): stable (31B.3 common stable finish, 4 cm; primary), topple, kept.
Effect = condition minus base on the same layouts, per engine; pooled over objects with equal weight. Intervals: paired
bootstrap over layout indices (the same index in every object, condition, run and engine; seed-2 layouts are shared by
the four object files). Selection regret: pick the best condition in one engine, loss in the other.

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q34e.py [--boot 2000] [--out output/vla/q34/report_e]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "output/vla/q34/report_e"))
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--edir", default=str(ROOT / "output/vla/q34/e"), help="trace folder (34E2: output/vla/q34/e3)")
ap.add_argument("--seed", type=int, default=2, help="layout seed in the file names (34E2: 3)")
args = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q34 as Q4  # noqa: E402  (outcome labels and disagreement terms of Step 34B)
sys.argv = _argv

OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
E = Path(args.edir)
SD = f"s{args.seed}"
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
CONDS = ["base", "v19c", "slow", "gr07", "gr13"]
ENGS = ["mj", "is"]
OUTC = ("stable", "topple", "kept")
RUNS = (1, 2, 3)
RNG = np.random.default_rng(3402)


def ci(x):
  return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def main():
  # layouts: every condition's run-1 start file must equal the base start file of the object
  check = {}
  for obj in OBJS:
    ref = np.load(E / f"mj_base_{obj}_{SD}_r1_init.npz")
    for c in CONDS[1:]:
      f = E / f"mj_{c}_{obj}_{SD}_r1_init.npz"
      if f.exists():
        d = np.load(f)
        check[f"{c}/{obj}"] = max(float(np.abs(d[k] - ref[k]).max()) for k in ref.files)
  ref0 = np.load(E / f"mj_base_cyl46x70_{SD}_r1_init.npz")
  for obj in OBJS[1:]:
    d = np.load(E / f"mj_base_{obj}_{SD}_r1_init.npz")
    check[f"xy_vs_cyl46x70/{obj}"] = float(np.abs(d["init_cube_pos"][:, :2] - ref0["init_cube_pos"][:, :2]).max())
  # Y[eng][cond][obj][outcome] : (runs, 128)
  Y, missing = {}, []
  for e in ENGS:
    for c in CONDS:
      for obj in OBJS:
        plate_xy = np.load(E / f"mj_base_{obj}_{SD}_r1_init.npz")["init_plate_pos"][:, :2]
        rows = {k: [] for k in OUTC}
        for r in RUNS:
          f = E / f"{e}_{c}_{obj}_{SD}_r{r}_trace.npz"
          if not f.exists():
            missing.append(str(f.name))
            continue
          o, _ = Q4.outcomes(f, e, plate_xy)
          for k in OUTC:
            rows[k].append(o[k])
        if rows["stable"]:
          Y.setdefault(e, {}).setdefault(c, {})[obj] = {k: np.stack(v).astype(float) for k, v in rows.items()}
  N = 128
  B = RNG.integers(0, N, (args.boot, N))
  S = {"layout_check": check, "missing": missing, "rates": {}, "effects": {}, "regret": {}, "base_excess": {}}
  L = ["# Step 34E: do MuJoCo and Isaac agree on which change helps?", "",
       f"Registered protocol: NOTES.md #step34ce (34E2: #step34e2). Layout seed {args.seed}, 128 per object, 3 runs per condition and engine. "
       "Offline labels only. Effects are condition minus base on the same layouts, in pp; pooled = equal-weight mean of "
       "the four objects. Brackets: 95% paired bootstrap over layouts.", "",
       f"Layout check (max abs difference of start files): {max(check.values()) if check else 'n/a'}. "
       f"Missing traces: {len(missing)}.", ""]

  def P(e, c, obj, k):  # per-layout rate over runs
    return Y[e][c][obj][k].mean(0)

  for k in OUTC:
    L += [f"## {k}", "", "Rates %:", "", "| condition | " + " | ".join(f"{o} MJ / IS" for o in OBJS) + " | pooled MJ / IS |",
          "|---|" + "---|" * (len(OBJS) + 1)]
    for c in CONDS:
      if not all(c in Y.get(e, {}) and all(o in Y[e][c] for o in OBJS) for e in ENGS):
        continue
      cells = []
      for o in OBJS:
        cells.append(f"{100 * P('mj', c, o, k).mean():.1f} / {100 * P('is', c, o, k).mean():.1f}")
        S["rates"][f"{k}/{c}/{o}"] = {e: float(P(e, c, o, k).mean()) for e in ENGS}
      pm = np.mean([P("mj", c, o, k).mean() for o in OBJS])
      pi = np.mean([P("is", c, o, k).mean() for o in OBJS])
      S["rates"][f"{k}/{c}/pooled"] = {"mj": float(pm), "is": float(pi)}
      L.append(f"| {c} | " + " | ".join(cells) + f" | {100 * pm:.1f} / {100 * pi:.1f} |")
    L += ["", "Effects vs base, pp (MuJoCo, Isaac, MuJoCo minus Isaac):", "",
          "| condition | object | MuJoCo | Isaac | difference | disagree (>= 5 pp, CI excl. 0) |", "|---|---|---|---|---|---|"]
    for c in CONDS[1:]:
      if not all(c in Y.get(e, {}) for e in ENGS):
        continue
      per = {}
      for o in OBJS + ["pooled"]:
        objs = OBJS if o == "pooled" else [o]
        dm = np.mean([P("mj", c, x, k) - P("mj", "base", x, k) for x in objs], 0)
        di = np.mean([P("is", c, x, k) - P("is", "base", x, k) for x in objs], 0)
        bm, bi = dm[B].mean(1), di[B].mean(1)
        bd = bm - bi
        r = dict(mj=float(dm.mean()), mj_ci=ci(bm), is_=float(di.mean()), is_ci=ci(bi), diff=float(dm.mean() - di.mean()),
                 diff_ci=ci(bd))
        r["disagree"] = bool(abs(r["diff"]) >= 0.05 and (r["diff_ci"][0] > 0 or r["diff_ci"][1] < 0))
        per[o] = r
        f_ = lambda v, cc: f"{100 * v:+.1f} [{100 * cc[0]:+.1f}, {100 * cc[1]:+.1f}]"  # noqa: E731
        L.append(f"| {c} | {o} | {f_(r['mj'], r['mj_ci'])} | {f_(r['is_'], r['is_ci'])} | {f_(r['diff'], r['diff_ci'])} | "
                 f"{'**yes**' if r['disagree'] else 'no'} |")
      S["effects"][f"{k}/{c}"] = per
    # selection regret on this outcome (higher is better for stable/kept, lower for topple)
    sign = -1.0 if k == "topple" else 1.0
    conds = [c for c in CONDS if all(c in Y.get(e, {}) for e in ENGS)]
    L += ["", "Selection regret (pick the best condition in one engine, loss in the other), pp:", "",
          "| scope | picked by MuJoCo | Isaac best | regret in Isaac | picked by Isaac | MuJoCo best | regret in MuJoCo |",
          "|---|---|---|---|---|---|---|"]
    for o in OBJS + ["pooled"]:
      objs = OBJS if o == "pooled" else [o]
      M = {e: np.stack([np.mean([P(e, c, x, k) for x in objs], 0) for c in conds]) for e in ENGS}  # (C, 128)
      def reg(m, i):
        vm, vi = sign * m.mean(1), sign * i.mean(1)
        pk = int(np.argmax(vm))
        return pk, int(np.argmax(vi)), float(vi.max() - vi[pk])
      pk_m, best_i, r_i = reg(M["mj"], M["is"])
      pk_i, best_m, r_m = reg(M["is"], M["mj"])
      bri = np.array([reg(M["mj"][:, b], M["is"][:, b])[2] for b in B])
      brm = np.array([reg(M["is"][:, b], M["mj"][:, b])[2] for b in B])
      S["regret"][f"{k}/{o}"] = dict(picked_by_mj=conds[pk_m], is_best=conds[best_i], regret_is=r_i, regret_is_ci=ci(bri),
                                     picked_by_is=conds[pk_i], mj_best=conds[best_m], regret_mj=r_m, regret_mj_ci=ci(brm))
      L.append(f"| {o} | {conds[pk_m]} | {conds[best_i]} | {100 * r_i:.1f} [{100 * ci(bri)[0]:.1f}, {100 * ci(bri)[1]:.1f}] | "
               f"{conds[pk_i]} | {conds[best_m]} | {100 * r_m:.1f} [{100 * ci(brm)[0]:.1f}, {100 * ci(brm)[1]:.1f}] |")
    # per-trial excess on base (fresh-layout replication of 34B)
    L += ["", "Per-trial excess disagreement on base (3 runs per engine), pp:", ""]
    for o in OBJS:
      a, b = Y["mj"]["base"][o][k], Y["is"]["base"][o][k]
      ex, _ = Q4.excess_ci(a.mean(0), b.mean(0), a.shape[0], b.shape[0], args.boot)
      S["base_excess"][f"{k}/{o}"] = ex
      L.append(f"- {o}: within MJ {100 * ex['within_a']:.1f}%, within IS {100 * ex['within_b']:.1f}%, cross "
               f"{100 * ex['cross']:.1f}%, excess {100 * ex['excess']:+.1f} [{100 * ex['lo']:+.1f}, {100 * ex['hi']:+.1f}]")
    L.append("")
  (OUT / "report.md").write_text("\n".join(L) + "\n")
  (OUT / "summary.json").write_text(json.dumps(S, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
