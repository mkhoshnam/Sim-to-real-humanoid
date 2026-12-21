"""Step 36 (offline, CPU): the exact 35A2 decision (c13 vs o07) under full feedback, balanced replay and shared-approach
hand-over. Registered protocol: output/vla/q36/protocol.md (SHA-256 in NOTES.md #step36).

E(mode, engine) = rate(c13) - rate(o07), per layout averaged over runs, sources (replay, on) and objects (equal weight).
C_dec(mode) = E_MuJoCo - E_Isaac. D_rep = C_dec(full) - C_dec(replay); D_on = C_dec(on) - C_dec(replay).
95% paired bootstrap over layout indices, 10,000 draws, stratified by seed (seed 7 first draw, seed 8 the next), seeds
weighted equally, numpy.random.default_rng(3600). Primary outcome: common stable finish (`stable`).

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q36.py [--boot 10000]   ->  output/vla/q36/report/report.md, summary.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--out", default=str(ROOT / "output/vla/q36/report"))
args = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q34 as Q4  # noqa: E402
import analyze_q35a as A5  # noqa: E402
sys.argv = _argv

Q = ROOT / "output/vla/q36"
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
SEEDS = [7, 8]
CONDS = ["base", "o07", "c13"]
ENGS = ["mj", "is"]
SRCS = ["M", "I"]
MODES = {"full": (None, 3), "replay": (SRCS, 2), "on": (SRCS, 1)}
OUTC = ("stable", "lift_hold", "kept", "lift3", "topple")
N = 128
TOL = 0.03


def files(mode, e, c, o, sd):
  srcs, runs = MODES[mode]
  if srcs is None:
    return {None: [Q / "full" / f"{e}_{c}_{o}_s{sd}_r{r}_trace.npz" for r in range(1, runs + 1)]}
  return {s: [Q / mode / f"{e}_{s}{c}_{o}_s{sd}_r{r}_trace.npz" for r in range(1, runs + 1)] for s in srcs}


def main():
  OUT = Path(args.out)
  OUT.mkdir(parents=True, exist_ok=True)
  # Y[mode][e][c][sd][src][obj][k] -> (N,) mean over runs
  Y, missing, valid, rates = {}, [], {}, {}
  for sd in SEEDS:
    for o in OBJS:
      plate_xy = np.load(Q / "full" / f"mj_base_{o}_s{sd}_r1_init.npz")["init_plate_pos"][:, :2]
      for mode in MODES:
        for c in CONDS:
          first = {}
          for e in ENGS:
            for s, fl in files(mode, e, c, o, sd).items():
              rows = {k: [] for k in OUTC}
              for f in fl:
                if not f.exists():
                  missing.append(f.name)
                  continue
                out, d = Q4.outcomes(f, e, plate_xy)
                out["lift3"], out["lift_hold"] = A5.lift_labels(d)
                for k in OUTC:
                  rows[k].append(out[k].astype(float))
                if f is fl[0]:
                  first[(e, s)] = d
                  if o == OBJS[0] and sd == SEEDS[0]:
                    rates[f"{mode}/{e}/{s}/{c}"] = A5.rate_steps(d)
              if rows["stable"]:
                Y.setdefault(mode, {}).setdefault(e, {}).setdefault(c, {}).setdefault(sd, {}).setdefault(s, {})[o] = \
                  {k: np.mean(v, 0) for k, v in rows.items()}
          if mode != "full":
            for s in SRCS:
              if ("mj", s) in first and ("is", s) in first:
                dm, di = first[("mj", s)], first[("is", s)]
                both = dm["alive"] & di["alive"]
                both[-1] = False
                if mode == "on":
                  u = np.load(Q / "src" / f"{s}_{o}_s{sd}_on.npz")["until"]
                  both &= np.arange(both.shape[0])[:, None] < u[None, :]
                diff = np.abs(dm["hand_tgt"] - di["hand_tgt"]).max(-1)[both]
                valid[f"{mode}/{s}/{c}/{o}/s{sd}"] = float(diff.max()) if diff.size else float("nan")

  def lay(mode, e, c, sd, k, srcs=None, objs=None):
    """(N,) per-layout rate averaged over sources and objects with equal weight."""
    cell = Y[mode][e][c][sd]
    ss = [s for s in cell if (srcs is None or s in srcs)]
    oo = objs or OBJS
    return np.mean([cell[s][o][k] for s in ss for o in oo], 0)

  rng = np.random.default_rng(3600)
  Bs = {sd: rng.integers(0, N, (args.boot, N)) for sd in SEEDS}

  def stat(fn):
    """fn(sd) -> (N,) per-layout values; returns point and 95% CI with seed-stratified bootstrap, equal seed weights."""
    v = {sd: fn(sd) for sd in SEEDS}
    pt = float(np.mean([v[sd].mean() for sd in SEEDS]))
    bs = np.mean([v[sd][Bs[sd]].mean(1) for sd in SEEDS], 0)
    return pt, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

  def E(mode, e, k, sd, a="c13", b="o07", srcs=None, objs=None):
    return lay(mode, e, a, sd, k, srcs, objs) - lay(mode, e, b, sd, k, srcs, objs)

  def C(mode, k, sd, a="c13", b="o07", srcs=None, objs=None):
    return E(mode, "mj", k, sd, a, b, srcs, objs) - E(mode, "is", k, sd, a, b, srcs, objs)

  f_ = lambda r: f"{100 * r[0]:+.1f} [{100 * r[1][0]:+.1f}, {100 * r[1][1]:+.1f}]"  # noqa: E731
  S = {"missing": missing, "validity_hand_tgt_maxdiff": valid, "rate_check": rates, "rates": {}, "stats": {},
       "hypotheses": {}}
  L = ["# Step 36: does balanced replay miss the actual 35A2 decision (c13 vs o07)?", "",
       "Registered protocol: output/vla/q36/protocol.md (SHA-256 in NOTES.md #step36). Seeds 7 and 8, four objects. "
       "pp; 95% paired bootstrap over layouts, seed-stratified, 10,000 draws.", "",
       f"Missing traces: {len(missing)}. Largest commanded hand-target difference between engines (replay: whole "
       f"episode; on: before the switch): {np.nanmax(list(valid.values())) if valid else 'n/a'} rad.", "",
       "Rate check (largest closing / opening step of the hand target, fraction of range; cyl46x70, seed 7, first run):", ""]
  for key, (cl, op) in sorted(rates.items()):
    L.append(f"- {key}: {cl:.3f} / {op:.3f}")
  L.append("")
  for k in OUTC:
    L += [f"## {k}", "", "Rates % (MJ / IS), pooled over seeds, objects and sources:", "",
          "| mode | base | o07 | c13 |", "|---|---|---|---|"]
    for mode in MODES:
      cells = []
      for c in CONDS:
        pm = np.mean([lay(mode, "mj", c, sd, k).mean() for sd in SEEDS])
        pi = np.mean([lay(mode, "is", c, sd, k).mean() for sd in SEEDS])
        S["rates"][f"{k}/{mode}/{c}"] = {"mj": float(pm), "is": float(pi)}
        cells.append(f"{100 * pm:.1f} / {100 * pi:.1f}")
      L.append(f"| {mode} | " + " | ".join(cells) + " |")
    L += ["", "c13 - o07 per engine and the decision disagreement C_dec = MJ - IS:", "",
          "| mode | MuJoCo c13 - o07 | Isaac c13 - o07 | C_dec | MuJoCo would pick | Isaac would pick |", "|---|---|---|---|---|---|"]
    for mode in MODES:
      rm = stat(lambda sd: E(mode, "mj", k, sd))
      ri = stat(lambda sd: E(mode, "is", k, sd))
      rc = stat(lambda sd: C(mode, k, sd))
      S["stats"][f"{k}/{mode}"] = {"E_mj": rm, "E_is": ri, "C_dec": rc}
      # descriptive only; topple is the one outcome where lower is better
      pick = lambda r: "c13" if (r[0] < 0 if k == "topple" else r[0] > 0) else "o07"  # noqa: E731
      L.append(f"| {mode} | {f_(rm)} | {f_(ri)} | {f_(rc)} | {pick(rm)} | {pick(ri)} |")
    d_rep = stat(lambda sd: C("full", k, sd) - C("replay", k, sd))
    d_on = stat(lambda sd: C("on", k, sd) - C("replay", k, sd))
    d_onf = stat(lambda sd: C("on", k, sd) - C("full", k, sd))
    S["stats"][f"{k}/D_rep"], S["stats"][f"{k}/D_on"], S["stats"][f"{k}/on_minus_full"] = d_rep, d_on, d_onf
    L += ["", f"D_rep = C_dec(full) - C_dec(replay): {f_(d_rep)}; D_on = C_dec(on) - C_dec(replay): {f_(d_on)}; "
          f"C_dec(on) - C_dec(full): {f_(d_onf)}", ""]
    if k == "stable":
      # per source, per seed, per object
      L += ["Per source (replay, on), C_dec:", "", "| mode | source M | source I |", "|---|---|---|"]
      for mode in ["replay", "on"]:
        L.append(f"| {mode} | " + " | ".join(f_(stat(lambda sd: C(mode, k, sd, srcs=[s])))
                                            for s in SRCS) + " |")
      L += ["", "Per seed, C_dec (point): " + "; ".join(
        f"s{sd}: " + ", ".join(f"{m} {100 * C(m, k, sd).mean():+.1f}" for m in MODES) for sd in SEEDS), ""]
      L += ["Per object, C_dec:", "", "| object | full | replay | on |", "|---|---|---|---|"]
      for o in OBJS:
        L.append(f"| {o} | " + " | ".join(f_(stat(lambda sd: C(m, k, sd, objs=[o])))
                                          for m in MODES) + " |")
      L += ["", "Decomposition of C_dec into (c13 - base) and (o07 - base) engine differences:", "",
            "| mode | c13 - base | o07 - base | c13 - o07 |", "|---|---|---|---|"]
      for mode in MODES:
        a = stat(lambda sd: C(mode, k, sd, "c13", "base"))
        b = stat(lambda sd: C(mode, k, sd, "o07", "base"))
        S["stats"][f"{k}/{mode}/decomp"] = {"c13_base": a, "o07_base": b}
        L.append(f"| {mode} | {f_(a)} | {f_(b)} | {f_(S['stats'][f'{k}/{mode}']['C_dec'])} |")
      rr = S["stats"][f"{k}/replay"]["C_dec"]
      eq = rr[1][0] > -TOL and rr[1][1] < TOL
      L += ["", f"Replay equivalence within +-3 pp (whole 95% CI of C_dec(replay) inside): {'yes' if eq else 'no'}.", ""]
      S["replay_equivalent"] = bool(eq)
  s = S["stats"]
  g1, g2, g3, g4 = s["stable/full"]["C_dec"], s["stable/D_rep"], s["stable/full"]["E_is"], s["stable/D_on"]
  S["hypotheses"] = {
    "G1": {"C_dec_full": g1, "pass": bool(g1[0] <= -TOL and g1[1][1] < 0)},
    "G2": {"D_rep": g2, "pass": bool(g2[0] <= -TOL and g2[1][1] < 0)},
    "G3": {"E_isaac_full": g3, "pass": bool(g3[1][0] > 0)},
    "G4": {"D_on": g4, "pass": bool(g4[0] <= -TOL and g4[1][1] < 0)}}
  L += ["## Registered hypotheses (common stable finish, pooled over seeds, objects and sources)", ""]
  for h, v in S["hypotheses"].items():
    key = [kk for kk in v if kk != "pass"][0]
    L.append(f"- {h}: {'PASS' if v['pass'] else 'not confirmed'} — {key} {f_(v[key])}")
  (OUT / "report.md").write_text("\n".join(L) + "\n")
  (OUT / "summary.json").write_text(json.dumps(S, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
