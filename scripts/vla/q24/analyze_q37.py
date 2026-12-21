"""Step 37 (offline, CPU): generality benchmark and registered predictor comparison ("Step 38").
Registered protocol: output/vla/q37/protocol.md (SHA-256 in NOTES.md #step37).

For policy p, mode m, engine e, contrast a - b: E = rate(a) - rate(b) per layout (mean over runs, sources, objects with equal
weight). C = E_MuJoCo - E_Isaac; D_rep = C(full) - C(replay). Paired layout bootstrap, seed-stratified (seed 9 first),
seeds weighted equally, 10,000 draws, numpy.random.default_rng(3700). Primary outcome: common stable finish.

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q37.py [--boot 10000]  ->  output/vla/q37/report_corrected/
       add --p4_ref as_run to reproduce the archived as-run report (output/vla/q37/report/).

Dec 21 correction (independent review, NOTES #review-37-dec21): the as-run predictor table scored P4 agreement against the
reference without the probe but took its flips from the full data. The default (--p4_ref consistent) uses the reference
without the probe for every P4 metric (predictor_scoring.score) and adds an exploratory probe-rotation check.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--q", default=str(ROOT / "output/vla/q37"))
ap.add_argument("--out", default=None)
ap.add_argument("--p4_ref", choices=("consistent", "as_run"), default="consistent")
args = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q34 as Q4  # noqa: E402
import analyze_q35a as A5  # noqa: E402
import predictor_scoring as PS  # noqa: E402
sys.argv = _argv

Q = Path(args.q)
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
SEEDS = [9, 10]
POLS = ["v17b", "v19c"]
CONDS = ["base", "o07", "c13", "slow"]
ENGS = ["mj", "is"]
SRCS = ["M", "I"]
MODES = {"full": (None, 2), "replay": (SRCS, 1)}
OUTC = ("stable", "lift_hold", "kept", "lift3", "topple")
CONTRASTS = [("o07", "base"), ("c13", "base"), ("slow", "base"), ("c13", "o07")]
N = 128
TOL = 0.03
EXPECT = {"v17b": ("2026-12-11_21-42-35_v17b_real", "v17b5400"), "v19c": ("2026-12-16_18-44-33_v19c_topple35", "v19c6199")}
SET = {"base": ("0.75", None), "o07": ("0.75", ("1.0", "0.7")), "c13": ("0.75", ("1.3", "1.0")), "slow": ("0.5", None)}


def path(mode, p, e, c, o, sd, s, r):
  if mode == "full":
    return Q / "full" / f"{p}_{e}_{c}_{o}_s{sd}_r{r}_trace.npz"
  return Q / "replay" / f"{p}_{e}_{s}{c}_{o}_s{sd}_r{r}_trace.npz"


def cmd_ok(log, p, e, c):
  """The logged command line has the policy, arm speed and rate flags of its setting."""
  if not log.exists():
    return False
  first = log.read_text(errors="ignore").splitlines()[:1]
  if not first or not first[0].startswith("CMD: "):
    return False
  cmd = first[0]
  run, exp = EXPECT[p]
  sp, rates = SET[c]
  ok = (run in cmd) if e == "mj" else (f"output/deploy/{exp}" in cmd)
  ok &= re.search(rf"--speed {re.escape(sp)}(\s|$)", cmd) is not None
  fl = ("--close_rate", "--open_rate") if e == "mj" else ("--grasp_close_rate", "--grasp_open_rate")
  if rates is None:
    ok &= fl[0] not in cmd and fl[1] not in cmd
  else:
    ok &= f"{fl[0]} {rates[0]} " in cmd + " " and f"{fl[1]} {rates[1]} " in cmd + " "
  return bool(ok)


def main():
  OUT = Path(args.out or Q / ("report" if args.p4_ref == "as_run" else "report_corrected"))
  OUT.mkdir(parents=True, exist_ok=True)
  # Y[p][mode][e][c][sd][src][obj][k] -> (N,) mean over runs
  Y, missing, valid_h, valid_a, rates, bad_cmd, layout = {}, [], {}, {}, {}, [], {}
  RUNS = {}  # (p, e, c, sd, o, r) -> (N,) stable, full mode, for the probe predictor
  for sd in SEEDS:
    for o in OBJS:
      i17 = np.load(Q / "full" / f"v17b_mj_base_{o}_s{sd}_r1_init.npz")
      plate_xy = i17["init_plate_pos"][:, :2]
      f19 = Q / "full" / f"v19c_mj_base_{o}_s{sd}_r1_init.npz"
      if f19.exists():
        i19 = np.load(f19)
        layout[f"{o}/s{sd}"] = float(max(np.abs(i17[k] - i19[k]).max() for k in i17.files
                                         if k.startswith("init_") and k in i19.files and i17[k].dtype.kind == "f"))
      for p in POLS:
        for mode, (srcs, runs) in MODES.items():
          for c in CONDS:
            first = {}
            for e in ENGS:
              for s in (srcs or [None]):
                rows = {k: [] for k in OUTC}
                for r in range(1, runs + 1):
                  f = path(mode, p, e, c, o, sd, s, r)
                  if not f.exists():
                    missing.append(f.name)
                    continue
                  if not cmd_ok(Path(str(f).replace("_trace.npz", ".log")), p, e, c):
                    bad_cmd.append(f.name)
                  out, d = Q4.outcomes(f, e, plate_xy)
                  out["lift3"], out["lift_hold"] = A5.lift_labels(d)
                  for k in OUTC:
                    rows[k].append(out[k].astype(float))
                  if mode == "full":
                    RUNS[(p, e, c, sd, o, r)] = out["stable"].astype(float)
                  if r == 1:
                    first[(e, s)] = d
                    if o == OBJS[0] and sd == SEEDS[0]:
                      rates[f"{p}/{mode}/{e}/{s}/{c}"] = A5.rate_steps(d)
                if rows["stable"]:
                  Y.setdefault(p, {}).setdefault(mode, {}).setdefault(e, {}).setdefault(c, {}).setdefault(sd, {}) \
                    .setdefault(s, {})[o] = {k: np.mean(v, 0) for k, v in rows.items()}
            if mode == "replay":
              for s in SRCS:
                if ("mj", s) in first and ("is", s) in first:
                  dm, di = first[("mj", s)], first[("is", s)]
                  both = dm["alive"] & di["alive"]
                  both[-1] = False
                  key = f"{p}/{s}/{c}/{o}/s{sd}"
                  dh = np.abs(dm["hand_tgt"] - di["hand_tgt"]).max(-1)[both]
                  valid_h[key] = float(dh.max()) if dh.size else float("nan")
                  b2 = both.copy()
                  b2[0] = False  # obs at t holds the action applied at t-1
                  da = np.abs(dm["obs"][..., 40:50] - di["obs"][..., 40:50]).max(-1)[b2]
                  valid_a[key] = float(da.max()) if da.size else float("nan")

  rng = np.random.default_rng(3700)
  Bs = {sd: rng.integers(0, N, (args.boot, N)) for sd in SEEDS}

  def lay(p, mode, e, c, sd, k, objs=None, runs=None):
    cell = Y[p][mode][e][c][sd]
    oo = objs or OBJS
    return np.mean([cell[s][o][k] for s in cell for o in oo], 0)

  def stat(fn, seeds=SEEDS):
    v = {sd: fn(sd) for sd in seeds}
    pt = float(np.mean([v[sd].mean() for sd in seeds]))
    bs = np.mean([v[sd][Bs[sd]].mean(1) for sd in seeds], 0)
    return pt, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

  def E(p, mode, e, k, sd, a, b, objs=None):
    return lay(p, mode, e, a, sd, k, objs) - lay(p, mode, e, b, sd, k, objs)

  def C(p, mode, k, sd, a, b, objs=None):
    return E(p, mode, "mj", k, sd, a, b, objs) - E(p, mode, "is", k, sd, a, b, objs)

  f_ = lambda r: f"{100 * r[0]:+.1f} [{100 * r[1][0]:+.1f}, {100 * r[1][1]:+.1f}]"  # noqa: E731
  flag = lambda r: bool(abs(r[0]) >= TOL and (r[1][0] > 0 or r[1][1] < 0))  # noqa: E731
  S = {"missing": missing, "bad_cmd": bad_cmd, "validity_hand_tgt_maxdiff": valid_h, "validity_last_action_maxdiff": valid_a,
       "layout_v19c_vs_v17b_maxdiff": layout, "rate_check": rates, "rates": {}, "stats": {}, "hypotheses": {}, "predictors": {}}
  mx = lambda dct: (np.nanmax(list(dct.values())) if dct else "n/a")  # noqa: E731
  L = ["# Step 37: generality benchmark (two policies, grip and arm changes, full feedback vs balanced replay)", "",
       "Registered protocol: output/vla/q37/protocol.md (SHA-256 in NOTES.md #step37). Seeds 9 and 10, four objects. pp; "
       f"95% paired bootstrap over layouts, seed-stratified, {args.boot} draws.", "",
       f"Validity: missing traces {len(missing)}; command lines not matching their setting {len(bad_cmd)}; largest "
       f"cross-engine difference in replay of the commanded hand target {mx(valid_h)} rad and of the recorded previous "
       f"raw action {mx(valid_a)}; V19c vs v17b MuJoCo start files, largest difference {mx(layout)}.", "",
       "Rate check (largest closing / opening step of the hand target, fraction of range; cyl46x70, seed 9, first run):", ""]
  for key, (cl, op) in sorted(rates.items()):
    L.append(f"- {key}: {cl:.3f} / {op:.3f}")
  L.append("")

  for k in OUTC:
    L += [f"## {k}", ""]
    for p in POLS:
      L += [f"### {p}", "", "Rates % (MJ / IS), pooled over seeds, objects (and sources):", "",
            "| mode | " + " | ".join(CONDS) + " |", "|---" * (len(CONDS) + 1) + "|"]
      for mode in MODES:
        cells = []
        for c in CONDS:
          pm = np.mean([lay(p, mode, "mj", c, sd, k).mean() for sd in SEEDS])
          pi = np.mean([lay(p, mode, "is", c, sd, k).mean() for sd in SEEDS])
          S["rates"][f"{p}/{k}/{mode}/{c}"] = {"mj": float(pm), "is": float(pi)}
          cells.append(f"{100 * pm:.1f} / {100 * pi:.1f}")
        L.append(f"| {mode} | " + " | ".join(cells) + " |")
      L += ["", "| contrast | mode | MuJoCo | Isaac | C = MJ − IS |", "|---|---|---|---|---|"]
      for a, b in CONTRASTS:
        for mode in MODES:
          rm = stat(lambda sd: E(p, mode, "mj", k, sd, a, b))
          ri = stat(lambda sd: E(p, mode, "is", k, sd, a, b))
          rc = stat(lambda sd: C(p, mode, k, sd, a, b))
          S["stats"][f"{p}/{k}/{a}-{b}/{mode}"] = {"E_mj": rm, "E_is": ri, "C": rc}
          L.append(f"| {a} − {b} | {mode} | {f_(rm)} | {f_(ri)} | {f_(rc)} |")
        dr = stat(lambda sd: C(p, "full", k, sd, a, b) - C(p, "replay", k, sd, a, b))
        S["stats"][f"{p}/{k}/{a}-{b}/D_rep"] = dr
        L.append(f"| {a} − {b} | D_rep = full − replay | | | {f_(dr)} |")
      L.append("")
      if k == "stable":
        L += ["Per seed, C (point; full / replay): " + "; ".join(
          f"{a}−{b}: " + ", ".join(f"s{sd} {100 * C(p, 'full', k, sd, a, b).mean():+.1f} / "
                                   f"{100 * C(p, 'replay', k, sd, a, b).mean():+.1f}" for sd in SEEDS)
          for a, b in CONTRASTS), ""]
        L += ["Per object, C(full) / C(replay):", "", "| object | " + " | ".join(f"{a} − {b}" for a, b in CONTRASTS) + " |",
              "|---" * (len(CONTRASTS) + 1) + "|"]
        for o in OBJS:
          L.append(f"| {o} | " + " | ".join(
            f"{f_(stat(lambda sd: C(p, 'full', k, sd, a, b, [o])))} / {f_(stat(lambda sd: C(p, 'replay', k, sd, a, b, [o])))}"
            for a, b in CONTRASTS) + " |")
        L.append("")

  s = S["stats"]
  g = lambda p, ab, m: s[f"{p}/stable/{ab}/{m}"]  # noqa: E731
  h1 = g("v19c", "c13-o07", "full")["C"]
  sg = 1.0 if h1[0] >= 0 else -1.0
  d19 = s["v19c/stable/c13-o07/D_rep"]
  sd19 = (sg * d19[0], sorted([sg * d19[1][0], sg * d19[1][1]]))
  h3c, h3d = g("v17b", "c13-o07", "full")["C"], s["v17b/stable/c13-o07/D_rep"]
  H = {"H1": {"C_dec_full_v19c": h1, "pass": flag(h1)}}
  H["H2"] = {"signed_D_rep_v19c": sd19, "pass": bool(H["H1"]["pass"] and sd19[0] >= TOL and sd19[1][0] > 0),
             "evaluated": H["H1"]["pass"]}
  H["H3"] = {"C_dec_full_v17b": h3c, "D_rep_v17b": h3d,
             "pass": bool(h3c[0] <= -TOL and h3c[1][1] < 0 and h3d[0] <= -TOL and h3d[1][1] < 0)}
  for p in POLS:
    cs = g(p, "slow-base", "full")["C"]
    H[f"H4_{p}"] = {"C_slow_full": cs, "D_rep_slow": s[f"{p}/stable/slow-base/D_rep"], "pass": flag(cs)}
  S["hypotheses"] = H
  L += ["## Registered hypotheses (common stable finish)", ""]
  for hk, v in H.items():
    vals = "; ".join(f"{kk} {f_(vv)}" for kk, vv in v.items() if kk not in ("pass", "evaluated"))
    st = "PASS" if v["pass"] else ("not evaluated (H1 failed)" if v.get("evaluated") is False else "not confirmed")
    L.append(f"- {hk}: {st} — {vals}")
  L.append("")

  # ---- registered predictor comparison (Step 38) ----
  items = [(p, f"{a}-{b}") for p in POLS for a, b in CONTRASTS]
  # probe: seed 9 run 1 only; truth without it: seed 9 run 2 + seed 10 runs 1-2
  def lr(p, e, c, sd, runs):
    return np.mean([np.mean([RUNS[(p, e, c, sd, o, r)] for r in runs], 0) for o in OBJS], 0)

  def Csub(p, a, b, sd, runs):
    return (lr(p, "mj", a, sd, runs) - lr(p, "mj", b, sd, runs)) - (lr(p, "is", a, sd, runs) - lr(p, "is", b, sd, runs))

  def ref_runs(p, a, b, runs_by_seed):
    """Reference from the given runs per seed, seeds weighted equally (as the registered T4 for seed 9 run 1)."""
    sds = list(runs_by_seed)
    v = [Csub(p, a, b, sd, runs_by_seed[sd]) for sd in sds]
    em = [(lr(p, e, a, sd, runs_by_seed[sd]) - lr(p, e, b, sd, runs_by_seed[sd])).mean() for e in ENGS for sd in sds]
    c = (float(np.mean([x.mean() for x in v])),
         [float(x) for x in np.percentile(np.mean([x[Bs[sd]].mean(1) for x, sd in zip(v, sds)], 0), [2.5, 97.5])])
    return dict(C=c, E_mj=float(np.mean(em[:len(sds)])), E_is=float(np.mean(em[len(sds):])))

  rows = []
  for p, ab in items:
    a, b = ab.split("-")
    T = g(p, ab, "full")
    full_c = T["C"]
    sens = flag(full_c)
    flip = bool(sens and np.sign(T["E_mj"][0]) != np.sign(T["E_is"][0]))
    P1 = g(p, ab, "replay")["C"]
    P2 = stat(lambda sd: E(p, "full", "mj", "stable", sd, a, b) - E(p, "replay", "mj", "stable", sd, a, b))
    P3 = stat(lambda sd: E(p, "full", "is", "stable", sd, a, b) - E(p, "replay", "is", "stable", sd, a, b))
    P4 = stat(lambda sd: Csub(p, a, b, sd, [1]), seeds=[9])
    v9 = Csub(p, a, b, 9, [2])
    v10 = Csub(p, a, b, 10, [1, 2])
    T4 = (float(np.mean([v9.mean(), v10.mean()])),
          [float(x) for x in np.percentile(np.mean([v9[Bs[9]].mean(1), v10[Bs[10]].mean(1)], 0), [2.5, 97.5])])
    r4 = ref_runs(p, a, b, {9: [2], 10: [1, 2]})
    assert np.isclose(r4["C"][0], T4[0]) and np.allclose(r4["C"][1], T4[1])
    rows.append(dict(policy=p, contrast=ab, T=full_c, sensitive=sens, flip=flip, P1=P1, P2=P2, P3=P3, P4=P4, T4=T4,
                     sensitive_T4=flag(T4), flip_T4=PS.is_flip(r4), ref_T4=r4,
                     ref_full=dict(C=full_c, E_mj=float(T["E_mj"][0]), E_is=float(T["E_is"][0]))))
  S["predictors"]["items"] = rows
  L += ["## Registered predictor comparison (Step 38, descriptive; stable finish)", "",
        "| policy | contrast | truth C(full) | sensitive | flip | P1 replay C | P2 MuJoCo gap | P3 Isaac gap | P4 probe C | "
        "truth w/o probe |", "|---|---|---|---|---|---|---|---|---|---|"]
  for r in rows:
    L.append(f"| {r['policy']} | {r['contrast']} | {f_(r['T'])} | {'yes' if r['sensitive'] else 'no'} | "
             f"{'yes' if r['flip'] else 'no'} | " + " | ".join(f"{f_(r[q])}{' *' if flag(r[q]) else ''}"
                                                            for q in ("P1", "P2", "P3", "P4", "T4")) + " |")
  L += ["", "(* = flagged: |score| ≥ 3 pp and 95% interval excluding 0)", ""]

  summ = {}
  for q in ("P1", "P2", "P3"):
    summ[q] = PS.score(rows, q, "ref_full")
  summ["P4"] = PS.score(rows, "P4", "ref_T4", flip_ref="ref_full" if args.p4_ref == "as_run" else None)
  S["predictors"]["summary"] = summ
  S["predictors"]["p4_ref"] = args.p4_ref
  names = {"P1": "replay, both engines", "P2": "MuJoCo-only feedback gap", "P3": "Isaac-only feedback gap",
           "P4": "closed-loop probe, both engines, 1/4 budget"}
  L += ["| predictor | flag agreement (of 8) | decision flips caught | sign agreement on sensitive items | Spearman |abs| | "
        "meets answer rule |", "|---|---|---|---|---|---|"]
  for q, v in summ.items():
    L.append(f"| {q} {names[q]} | {v['flag_agreement']} | {v['flips_caught']} / {v['flips']} | {v['sign_ok']} / "
             f"{v['sensitive']} | {v['spearman']:+.2f} | {'yes' if v['meets_answer_rule'] else 'no'} |")
  cheap = [q for q in ("P1", "P2", "P3", "P4") if summ[q]["meets_answer_rule"]]
  S["predictors"]["answer"] = "predictable cheaply" if cheap else "needs closed-loop evaluation in both engines"
  L += ["", f"Registered answer rule: **{S['predictors']['answer']}**" + (f" (by {', '.join(cheap)})" if cheap else "") + ".", ""]
  if args.p4_ref == "consistent":
    L += ["## Dec 21 correction: P4 scored against one reference", "",
          "P4 agreement, flips and signs all use the reference recomputed without the probe (seed 9 run 1). The as-run "
          "report (output/vla/q37/report/) took P4's flips from the full data. P1–P3 are unchanged.", "",
          "| policy | contrast | reference w/o probe: E MuJoCo | E Isaac | C | sensitive | flip | P4 flagged |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
      r4 = r["ref_T4"]
      L.append(f"| {r['policy']} | {r['contrast']} | {100 * r4['E_mj']:+.1f} | {100 * r4['E_is']:+.1f} | {f_(r4['C'])} | "
               f"{'yes' if flag(r4['C']) else 'no'} | {'yes' if r['flip_T4'] else 'no'} | {'yes' if flag(r['P4']) else 'no'} |")
    # exploratory: every seed/run as the probe; reference = remaining runs (shares layouts) or the other seed only
    L += ["", "### Exploratory probe rotation (overlapping splits, not independent replications)", "",
          "| probe | reference = remaining runs: agreement, flips caught | reference = other seed only: agreement, "
          "flips caught |", "|---|---|---|"]
    rot = {}
    for sd0, r0 in ((9, 1), (9, 2), (10, 1), (10, 2)):
      o_sd = 10 if sd0 == 9 else 9
      cells = []
      for name, rbs in (("remaining", {sd0: [3 - r0], o_sd: [1, 2]}), ("other_seed", {o_sd: [1, 2]})):
        rr = [dict(P=stat(lambda sd: Csub(p, a, b, sd, [r0]), seeds=[sd0]), R=ref_runs(p, a, b, rbs))
              for p, ab in items for a, b in [ab.split("-")]]
        sc = PS.score(rr, "P", "R")
        rot[f"s{sd0}r{r0}/{name}"] = sc
        cells.append(f"{sc['flag_agreement']}/8, {sc['flips_caught']}/{sc['flips']}" + (" (meets rule)" if sc["meets_answer_rule"] else ""))
      L.append(f"| seed {sd0} run {r0} | " + " | ".join(cells) + " |")
    S["predictors"]["probe_rotation"] = rot
    L.append("")
  (OUT / "report.md").write_text("\n".join(L) + "\n")
  (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=float))
  print("\n".join(L[-40:]))


if __name__ == "__main__":
  main()
