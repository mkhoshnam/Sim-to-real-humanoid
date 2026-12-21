"""Step 39 (offline, CPU): registered tests H1-H3 and the decision-procedure comparison.
Registered protocol: output/vla/q39/protocol.md (SHA-256 in NOTES.md #step39). Written before any Step 39 data existed.

E = rate(a) - rate(b) per layout (mean over runs and objects, objects weighted equally), C = E_MuJoCo - E_Isaac. Paired
layout bootstrap, seed-stratified (seed 11 first), seeds weighted equally, 10,000 draws, default_rng(3900). Primary outcome:
common stable finish. Procedures: protocol §5 (orders rng 3901, stability bootstrap rng 3902).

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q39.py [--boot 10000] [--pols v17b,v15,v13]
       -> output/vla/q39/report/{report.md,summary.json}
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
ap.add_argument("--orders", type=int, default=200)
ap.add_argument("--stab", type=int, default=200)
ap.add_argument("--pols", default=None, help="default: policies found in the queue script")
ap.add_argument("--q", default=str(ROOT / "output/vla/q39"))
ap.add_argument("--out", default=None)
args = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q34 as Q4  # noqa: E402
import predictor_scoring as PS  # noqa: E402
sys.argv = _argv

Q = Path(args.q)
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
SEEDS = [11, 12]
RUNS = [1, 2, 3]
ENGS = ["mj", "is"]
CONDS = ["base", "o07", "c13", "slow", "fast"]
N = 128
TOL = PS.TOL
COST = {"mj": 0.54, "is": 3.33}  # lane-seconds per episode, registered (Steps 36/37 lane logs)
FAM = {"F1": ["base", "o07", "c13"], "F2": ["base", "slow", "fast"]}
PRIOR = {"F1": "c13", "F2": "slow"}
CONTRASTS = [("c13", "o07"), ("o07", "base"), ("c13", "base"), ("slow", "base"), ("fast", "base"), ("fast", "slow")]
RUN_DIR = {"v17b": "2026-12-11_21-42-35_v17b_real", "v15": "2026-12-11_14-03-05_v15_bodysafe",
           "v13": "2026-12-05_18-37-18_v13"}
EXPORT = {"v17b": "output/deploy/v17b5400", "v15": "v15_bodysafe/export", "v13": "2026-12-05_18-37-18_v13/export"}
SET = {"base": ("0.75", None), "o07": ("0.75", ("1.0", "0.7")), "c13": ("0.75", ("1.3", "1.0")), "slow": ("0.5", None),
       "fast": ("1.0", None)}


def pols():
  if args.pols:
    return args.pols.split(",")
  m = re.search(r'POLS="([^"]+)"', (Q / "queue.sh").read_text())
  return m.group(1).split()


def cmd_ok(log, p, e, c):
  if not log.exists():
    return False
  first = log.read_text(errors="ignore").splitlines()[:1]
  if not first or not first[0].startswith("CMD: "):
    return False
  cmd = first[0] + " "
  sp, rates = SET[c]
  ok = (RUN_DIR.get(p, "\0") in cmd) if e == "mj" else (EXPORT.get(p, "\0") in cmd)  # unknown policy: invalid
  ok &= f"--speed {sp} " in cmd
  fl = ("--close_rate", "--open_rate") if e == "mj" else ("--grasp_close_rate", "--grasp_open_rate")
  ok &= (fl[0] not in cmd and fl[1] not in cmd) if rates is None else \
    (f"{fl[0]} {rates[0]} " in cmd and f"{fl[1]} {rates[1]} " in cmd)
  if e == "is":
    ok &= "--init_from output/vla/q39/full/v17b_mj_base_" in cmd
  return bool(ok)


def main():
  P = pols()
  OUT = Path(args.out or Q / "report")
  OUT.mkdir(parents=True, exist_ok=True)
  Y, missing, bad = {}, [], []  # Y[(p, e, c, sd)] -> (3, 4, N) stable
  for sd in SEEDS:
    plate = {o: np.load(Q / "full" / f"v17b_mj_base_{o}_s{sd}_r1_init.npz")["init_plate_pos"][:, :2] for o in OBJS}
    for p in P:
      for e in ENGS:
        for c in CONDS:
          arr = np.full((len(RUNS), len(OBJS), N), np.nan)
          for i, r in enumerate(RUNS):
            for j, o in enumerate(OBJS):
              f = Q / "full" / f"{p}_{e}_{c}_{o}_s{sd}_r{r}_trace.npz"
              if not f.exists():
                missing.append(f.name)
                continue
              if not cmd_ok(Path(str(f).replace("_trace.npz", ".log")), p, e, c):
                bad.append(f.name)
              arr[i, j] = Q4.outcomes(f, e, plate[o])[0]["stable"].astype(float)
          Y[(p, e, c, sd)] = arr
  S = {"policies": P, "missing": missing, "bad_cmd": bad, "rates": {}, "stats": {}, "hypotheses": {}, "procedures": {}}
  L = ["# Step 39: grip and arm-speed decisions in v17b and its frozen ancestors; decision procedures", "",
       f"Registered protocol: output/vla/q39/protocol.md. Policies {', '.join(P)}; seeds 11, 12; 3 runs; 4 objects; "
       f"stable finish; pp; 95% paired layout bootstrap, seed-stratified, {args.boot} draws.", "",
       f"Validity: missing traces {len(missing)}; command lines not matching their setting {len(bad)}.", ""]
  if missing:
    L += ["**Missing traces: the registered analysis needs all of them.**", ""]

  rng = np.random.default_rng(3900)
  Bs = {sd: rng.integers(0, N, (args.boot, N)) for sd in SEEDS}

  def lay(p, e, c, sd):
    return np.nanmean(Y[(p, e, c, sd)], (0, 1))  # (N,) per layout, objects weighted equally

  def stat(fn):
    v = {sd: fn(sd) for sd in SEEDS}
    pt = float(np.mean([v[sd].mean() for sd in SEEDS]))
    bs = np.mean([v[sd][Bs[sd]].mean(1) for sd in SEEDS], 0)
    return pt, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

  f_ = lambda r: f"{100 * r[0]:+.1f} [{100 * r[1][0]:+.1f}, {100 * r[1][1]:+.1f}]"  # noqa: E731
  for p in P:
    L += [f"## {p}", "", "| setting | MuJoCo % | Isaac % |", "|---|---|---|"]
    for c in CONDS:
      rm = np.mean([lay(p, "mj", c, sd).mean() for sd in SEEDS])
      ri = np.mean([lay(p, "is", c, sd).mean() for sd in SEEDS])
      S["rates"][f"{p}/{c}"] = {"mj": float(rm), "is": float(ri)}
      L.append(f"| {c} | {100 * rm:.1f} | {100 * ri:.1f} |")
    L += ["", "| contrast | E MuJoCo | E Isaac | C = MJ − IS | per seed C |", "|---|---|---|---|---|"]
    for a, b in CONTRASTS:
      em = stat(lambda sd: lay(p, "mj", a, sd) - lay(p, "mj", b, sd))
      ei = stat(lambda sd: lay(p, "is", a, sd) - lay(p, "is", b, sd))
      cc = stat(lambda sd: (lay(p, "mj", a, sd) - lay(p, "mj", b, sd)) - (lay(p, "is", a, sd) - lay(p, "is", b, sd)))
      S["stats"][f"{p}/{a}-{b}"] = {"E_mj": em, "E_is": ei, "C": cc}
      per = ", ".join(f"s{sd} {100 * ((lay(p, 'mj', a, sd) - lay(p, 'mj', b, sd)) - (lay(p, 'is', a, sd) - lay(p, 'is', b, sd))).mean():+.1f}"
                      for sd in SEEDS)
      L.append(f"| {a} − {b} | {f_(em)} | {f_(ei)} | {f_(cc)}{' *' if PS.flag(cc) else ''} | {per} |")
    L += ["", "(* flagged: |C| ≥ 3 pp, interval excludes 0)", ""]

  st = S["stats"]
  H = {}
  if "v17b" in P:
    c = st["v17b/c13-o07"]["C"]
    H["H1_v17b"] = {"C": c, "pass": bool(c[0] <= -TOL and c[1][1] < 0)}
  for p in P:
    if p != "v17b":
      c = st[f"{p}/c13-o07"]["C"]
      H[f"H2_{p}"] = {"C": c, "pass": PS.flag(c), "same_sign_as_v17b": bool(np.sign(c[0]) == -1)}
  for p in P:
    cs, cf = st[f"{p}/slow-base"]["C"], st[f"{p}/fast-base"]["C"]
    H[f"H3_{p}"] = {"C_slow": cs, "C_fast": cf, "flagged": int(PS.flag(cs)) + int(PS.flag(cf))}
  outside = sum(H[f"H2_{p}"]["pass"] for p in P if p != "v17b") + sum(H[f"H3_{p}"]["flagged"] for p in P if p != "v17b")
  H["kill"] = {"triggered": bool(H.get("H1_v17b", {}).get("pass", False) and outside == 0), "flags_outside_v17b": outside}
  S["hypotheses"] = H
  L += ["## Registered tests", ""]
  for k, v in H.items():
    L.append(f"- {k}: " + "; ".join(f"{kk} {f_(vv) if isinstance(vv, tuple) else vv}" for kk, vv in v.items()))
  L.append("")

  # ---------------- decision procedures (protocol §5) ----------------
  ro = np.random.default_rng(3901)
  rs = np.random.default_rng(3902)
  T = len(RUNS) * len(OBJS) * N
  gidx = np.tile(np.arange(N), len(RUNS) * len(OBJS))  # layout index of each episode, order (run, object, layout)

  def flat(p, e, c, sd):
    return Y[(p, e, c, sd)].reshape(-1)

  def est_L(rate):
    """rate[e] -> (..., K); estimated larger shortfall to each engine's best, per setting."""
    return np.max([rate[e].max(-1, keepdims=True) - rate[e] for e in ENGS], 0)

  def summarise(sums, cnts, B):
    """sums/cnts[e]: (K, N) per-layout sums and counts of the data used; B: (D, N) layout bootstrap -> pick, stability."""
    rate = {e: sums[e].sum(1) / cnts[e].sum(1) for e in ENGS}
    pick = int(np.argmin(est_L(rate)))
    rb = {e: sums[e][:, B].sum(2).T / np.maximum(cnts[e][:, B].sum(2).T, 1) for e in ENGS}  # (D, K)
    picks = np.argmin(est_L(rb), 1)
    order = np.argsort(est_L(rate), kind="stable")
    return pick, float((picks == pick).mean()), int(order[1])

  def per_layout(x, mask):
    return np.bincount(gidx, weights=x * mask, minlength=N), np.bincount(gidx, weights=mask.astype(float), minlength=N)

  rows = []
  for p in P:
    for fam, sets in FAM.items():
      K = len(sets)
      for s_sel, s_ev in ((11, 12), (12, 11)):
        ref = {e: np.array([flat(p, e, c, s_ev).mean() for c in sets]) for e in ENGS}
        Lref = est_L(ref)
        eff = {e: ref[e] - ref[e][0] for e in ENGS}
        worst_eff = np.min([eff[e] for e in ENGS], 0)

        def score(k):
          return dict(loss=float(Lref[k]), harmful=bool(k != 0 and worst_eff[k] <= -0.02),
                      missed=bool(k == 0 and (worst_eff[1:] >= 0.02).any()), pick=sets[k])
        sel = {e: np.array([flat(p, e, c, s_sel).mean() for c in sets]) for e in ENGS}
        res = {"base": dict(score(0), cost=0.0), "prior": dict(score(sets.index(PRIOR[fam])), cost=0.0),
               "mj_only": dict(score(int(np.argmax(sel["mj"]))), cost=K * T * COST["mj"] / 60),
               "is_only": dict(score(int(np.argmax(sel["is"]))), cost=K * T * COST["is"] / 60),
               "both_full": dict(score(int(np.argmin(est_L(sel)))), cost=K * T * (COST["mj"] + COST["is"]) / 60)}
        ad = []
        full = np.ones(T, bool)
        for _ in range(args.orders):
          rank = np.argsort(np.argsort(ro.random(T)))
          m384 = rank < 384
          B = rs.integers(0, N, (args.stab, N))
          sums, cnts = {"mj": np.zeros((K, N)), "is": np.zeros((K, N))}, {"mj": np.zeros((K, N)), "is": np.zeros((K, N))}
          for k, c in enumerate(sets):
            sums["mj"][k], cnts["mj"][k] = per_layout(flat(p, "mj", c, s_sel), full)
            sums["is"][k], cnts["is"][k] = per_layout(flat(p, "is", c, s_sel), m384)
          pick, stab, runner = summarise(sums, cnts, B)
          cost = K * (T * COST["mj"] + 384 * COST["is"]) / 60
          esc = stab < 0.9
          if esc:
            for k in (pick, runner):
              sums["is"][k], cnts["is"][k] = per_layout(flat(p, "is", sets[k], s_sel), full)
            cost += 2 * (T - 384) * COST["is"] / 60
            pick, stab, _ = summarise(sums, cnts, B)
            if stab < 0.9:
              pick = 0
          sc = score(pick)
          ad.append((sc["loss"], sc["harmful"], sc["missed"], cost, esc, pick))
        ad = np.array(ad, dtype=float)
        res["adaptive"] = dict(loss=float(ad[:, 0].mean()), harmful=float(ad[:, 1].mean()), missed=float(ad[:, 2].mean()),
                               cost=float(ad[:, 3].mean()), escalated=float(ad[:, 4].mean()),
                               pick={sets[k]: float((ad[:, 5] == k).mean()) for k in range(K)})
        rows.append(dict(policy=p, family=fam, sel=s_sel, ev=s_ev, ref_rates={e: ref[e].tolist() for e in ENGS},
                         ref_loss=Lref.tolist(), procs=res))
  S["procedures"]["rows"] = rows
  names = ["base", "prior", "mj_only", "is_only", "both_full", "adaptive"]
  agg = {q: {k: float(np.mean([float(r["procs"][q][k]) for r in rows])) for k in ("loss", "harmful", "missed", "cost")}
         for q in names}
  S["procedures"]["mean"] = agg
  a, b, pr = agg["adaptive"], agg["both_full"], agg["prior"]
  verdict = dict(a_loss_within_0p5=bool(a["loss"] <= b["loss"] + 0.005), b_cost_le_60pct=bool(a["cost"] <= 0.6 * b["cost"]),
                 c_harmful_le=bool(a["harmful"] <= b["harmful"] + 1e-9), d_vs_prior=bool(a["loss"] <= pr["loss"] + 0.005))
  verdict["useful"] = bool(all(verdict.values()))
  S["procedures"]["verdict"] = verdict
  L += ["## Decision procedures (protocol §5; two-fold cross-fitting; loss = larger shortfall to each engine's best on the "
        "evaluation seed)", "", "| policy | family | select → evaluate | " + " | ".join(names) + " |",
        "|---" * (3 + len(names)) + "|"]
  for r in rows:
    cells = []
    for q in names:
      v = r["procs"][q]
      pk = v["pick"] if isinstance(v["pick"], str) else "/".join(f"{k} {100 * x:.0f}%" for k, x in v["pick"].items() if x > 0)
      cells.append(f"{100 * v['loss']:.2f} ({pk})")
    L.append(f"| {r['policy']} | {r['family']} | {r['sel']} → {r['ev']} | " + " | ".join(cells) + " |")
  L += ["", "| procedure | mean loss pp | harmful adoptions (share) | missed improvements (share) | lane-min per problem |",
        "|---|---|---|---|---|"]
  for q in names:
    v = agg[q]
    L.append(f"| {q} | {100 * v['loss']:.2f} | {v['harmful']:.2f} | {v['missed']:.2f} | {v['cost']:.0f} |")
  L += ["", f"adaptive escalated in {np.mean([r['procs']['adaptive']['escalated'] for r in rows]):.2f} of selections.",
        "", "Verdict rule (a) loss within 0.5 pp of both_full, (b) cost ≤ 60% of both_full, (c) harmful adoptions ≤ "
        "both_full, (d) loss ≤ prior + 0.5 pp: " + ", ".join(f"{k} {v}" for k, v in verdict.items()) + ".", ""]
  (OUT / "report.md").write_text("\n".join(L) + "\n")
  (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=float))
  print("\n".join(L))


if __name__ == "__main__":
  main()
