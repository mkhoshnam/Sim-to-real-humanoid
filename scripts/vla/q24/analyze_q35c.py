"""Step 35C (offline, CPU): hand-over test, closing rate x engine. Registered protocol: NOTES.md #step35c.

The 35B replay actions (sources M = MuJoCo, I = Isaac; 35A base run 1, seed 4) are applied identically in both engines up
to a per-env switch step, then the frozen policy acts. Switch "on" = start of the source's first grasp attempt (shared
approach, the policy grasps); "end" = end of the first attempt (shared approach and first grasp, the policy decides
afterwards). Closing rate c07 / base / c13, 2 runs. Outcomes as 35B (lift_hold primary).
C_close = (c13 - c07)_MuJoCo - (c13 - c07)_Isaac, pooled over sources and objects; paired bootstrap over layouts (the
same layout index in every source and switch). Reference rows: 35A closed loop and 35B open loop (their own reports).
Validity: commanded hand targets identical in both engines before the switch; the policy changes the action after it.

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q35c.py [--boot 2000] [--out output/vla/q35/report_c]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "output/vla/q35/report_c"))
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q34 as Q4  # noqa: E402
import analyze_q35a as A5  # noqa: E402
sys.argv = _argv

Q = ROOT / "output/vla/q35"
E = Q / "c"
INIT = Q / "a"
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
SRCS = ["M", "I"]
SWS = ["on", "end"]
CONDS = ["c07", "base", "c13"]
ENGS = ["mj", "is"]
OUTC = ("lift_hold", "lift3", "topple", "stable", "kept")
RNG = np.random.default_rng(3505)
N = 128


def ci(x):
  return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def main():
  OUT = Path(args.out)
  OUT.mkdir(parents=True, exist_ok=True)
  Y, missing, pre_tgt, post_change = {}, [], {}, {}
  for sw in SWS:
    for s in SRCS:
      for obj in OBJS:
        until = np.load(E / f"replay_{sw}" / f"{s}_{obj}.npz")["until"]
        rp = np.load(E / f"replay_{sw}" / f"{s}_{obj}.npz")["act"]
        plate_xy = np.load(INIT / f"mj_base_{obj}_s4_r1_init.npz")["init_plate_pos"][:, :2]
        for c in CONDS:
          D = {}
          for e in ENGS:
            rows = {k: [] for k in OUTC}
            for r in (1, 2):
              f = E / f"{e}_{sw}_{s}{c}_{obj}_s4_r{r}_trace.npz"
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
              Y.setdefault(sw, {}).setdefault(e, {}).setdefault(s, {}).setdefault(c, {})[obj] = \
                {k: np.mean(v, 0) for k, v in rows.items()}
          if len(D) == 2:
            T = D["mj"]["alive"].shape[0]
            tt = np.arange(T)[:, None]
            pre = (tt < until[None, :]) & D["mj"]["alive"] & D["is"]["alive"]
            pre[-1] = False
            pre_tgt[f"{sw}/{s}/{c}/{obj}"] = float(np.abs(D["mj"]["hand_tgt"] - D["is"]["hand_tgt"]).max(-1)[pre].max()) \
              if pre.any() else float("nan")
            # policy takes over: applied action (next obs' last action) differs from the replay within 0.5 s of the switch
            for e in ENGS:
              ob = D[e]["obs"][..., 40:50]
              al = D[e]["alive"]
              ch = []
              for n in range(N):
                u = int(until[n])
                if u >= T - 26 or not al[min(u + 25, T - 1), n]:
                  continue
                ch.append(bool(np.abs(ob[u + 1:u + 26, n] - rp[u:u + 25, n]).max() > 1e-3))
              post_change[f"{sw}/{e}/{s}/{c}/{obj}"] = float(np.mean(ch)) if ch else float("nan")
  B = RNG.integers(0, N, (args.boot, N))
  f_ = lambda v, cc: f"{100 * v:+.1f} [{100 * cc[0]:+.1f}, {100 * cc[1]:+.1f}]"  # noqa: E731
  S = {"missing": missing, "pre_switch_hand_tgt_maxdiff": pre_tgt, "post_switch_action_changed": post_change,
       "rates": {}, "contrasts": {}, "hypotheses": {}}
  pc = [v for v in post_change.values() if not np.isnan(v)]
  L = ["# Step 35C: hand-over test, closing rate x engine", "",
       "Registered protocol: NOTES.md #step35c. Shared replay of the 35B commands until the switch, then frozen v17b 5400. "
       "Switch on = start of the source's first grasp attempt; end = end of it. Seed 4, closing rate x0.7 / 1.0 / 1.3, 2 runs. "
       "pp; pooled = equal-weight mean over objects (and sources); 95% paired bootstrap over layouts.", "",
       f"Missing traces: {len(missing)}. Largest commanded hand-target difference between engines before the switch: "
       f"{np.nanmax(list(pre_tgt.values())) if pre_tgt else 'n/a'} rad. Share of envs whose applied action departs from the "
       f"replay within 0.5 s after the switch: min {min(pc) if pc else float('nan'):.2f}, median "
       f"{np.median(pc) if pc else float('nan'):.2f}.", ""]

  def P(sw, e, s, c, o, k):
    return Y[sw][e][s][c][o][k]

  def contrast(sw, k, ss, objs):
    dm = np.mean([P(sw, "mj", x, "c13", y, k) - P(sw, "mj", x, "c07", y, k) for x in ss for y in objs], 0)
    di = np.mean([P(sw, "is", x, "c13", y, k) - P(sw, "is", x, "c07", y, k) for x in ss for y in objs], 0)
    return dm, di

  for k in OUTC:
    L += [f"## {k}", "", "Rates %, pooled over objects (MJ / IS):", "", "| switch | source | c07 | base | c13 |",
          "|---|---|---|---|---|"]
    for sw in SWS:
      for s in SRCS:
        cells = []
        for c in CONDS:
          pm = np.mean([P(sw, "mj", s, c, o, k).mean() for o in OBJS])
          pi = np.mean([P(sw, "is", s, c, o, k).mean() for o in OBJS])
          S["rates"][f"{k}/{sw}/{s}/{c}"] = {"mj": float(pm), "is": float(pi)}
          cells.append(f"{100 * pm:.1f} / {100 * pi:.1f}")
        L.append(f"| {sw} | {s} | " + " | ".join(cells) + " |")
    L += ["", "Closing contrast c13 - c07, pp:", "", "| switch | source | object | MuJoCo | Isaac | MuJoCo minus Isaac |",
          "|---|---|---|---|---|---|"]
    for sw in SWS:
      for s in SRCS + ["both"]:
        ss = SRCS if s == "both" else [s]
        for o in OBJS + ["pooled"]:
          objs = OBJS if o == "pooled" else [o]
          dm, di = contrast(sw, k, ss, objs)
          bm, bi = dm[B].mean(1), di[B].mean(1)
          r = dict(mj=float(dm.mean()), mj_ci=ci(bm), is_=float(di.mean()), is_ci=ci(bi),
                   diff=float(dm.mean() - di.mean()), diff_ci=ci(bm - bi))
          S["contrasts"][f"{k}/{sw}/{s}/{o}"] = r
          if o == "pooled" or s == "both":
            L.append(f"| {sw} | {s} | {o} | {f_(r['mj'], r['mj_ci'])} | {f_(r['is_'], r['is_ci'])} | "
                     f"{f_(r['diff'], r['diff_ci'])} |")
    # end minus on, paired
    dm_on, di_on = contrast("on", k, SRCS, OBJS)
    dm_en, di_en = contrast("end", k, SRCS, OBJS)
    x = (dm_en - di_en) - (dm_on - di_on)
    S["contrasts"][f"{k}/end_minus_on"] = dict(diff=float(x.mean()), diff_ci=ci(x[B].mean(1)))
    L += ["", f"C_close(end) - C_close(on), pooled: {f_(float(x.mean()), ci(x[B].mean(1)))}", ""]

  # reference rows from 35A (closed loop) and 35B (open loop), same layouts
  try:
    ra = json.load(open(Q / "report_a/summary.json"))["contrasts"]["lift_hold/close/pooled"]
    rb = json.load(open(Q / "report_b/summary.json"))["contrasts"]["lift_hold/both/pooled"]
    ron, ren = S["contrasts"]["lift_hold/on/both/pooled"], S["contrasts"]["lift_hold/end/both/pooled"]
    L += ["## Sustained lift: C_close along the hand-over point (seed 4 layouts)", "",
          "| policy in control | MuJoCo c13 - c07 | Isaac c13 - c07 | C_close |", "|---|---|---|---|"]
    for name, r in [("whole episode (35A closed loop)", ra), ("from the first grasp (35C on)", ron),
                    ("after the first grasp (35C end)", ren), ("never (35B open loop)", rb)]:
      L.append(f"| {name} | {f_(r['mj'], r['mj_ci'])} | {f_(r['is_'], r['is_ci'])} | {f_(r['diff'], r['diff_ci'])} |")
    L.append("")
  except (FileNotFoundError, KeyError) as ex:
    L += [f"(reference rows unavailable: {ex})", ""]

  r_on = S["contrasts"]["lift_hold/on/both/pooled"]
  r_em = S["contrasts"]["lift_hold/end_minus_on"]
  S["hypotheses"]["F1"] = dict(C_close_on=r_on["diff"], ci=r_on["diff_ci"],
                               **{"pass": bool(r_on["diff"] <= -0.05 and r_on["diff_ci"][1] < 0)})
  S["hypotheses"]["F2"] = dict(end_minus_on=r_em["diff"], ci=r_em["diff_ci"],
                               **{"pass": bool(r_em["diff"] >= 0.05 and r_em["diff_ci"][0] > 0)})
  L += ["## Registered hypotheses (sustained lift, pooled over sources and objects)", ""]
  for h, v in S["hypotheses"].items():
    det = ", ".join(f"{kk} {100 * vv:+.1f}" if isinstance(vv, float) else f"{kk} [{100 * vv[0]:+.1f}, {100 * vv[1]:+.1f}]"
                    for kk, vv in v.items() if kk != "pass")
    L.append(f"- {h}: {'PASS' if v['pass'] else 'not confirmed'} — {det}")
  (OUT / "report.md").write_text("\n".join(L) + "\n")
  (OUT / "summary.json").write_text(json.dumps(S, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
