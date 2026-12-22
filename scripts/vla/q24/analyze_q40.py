"""Step 40 (offline, CPU): registered tests H1-H4 and the decision test of the "both engines must agree" rule.
Registered protocol: output/vla/q40/protocol.md (SHA-256 in NOTES.md #step40). Written before any Step 40 data existed.

E = rate(a) - rate(b) per layout (mean over runs and objects, objects weighted equally), C = E_MuJoCo - E_Isaac. Paired
layout bootstrap, seed-stratified (seed 13 first), seeds weighted equally, 10,000 draws, default_rng(4000). Outcomes:
common stable finish (analyze_q31b3.score, as analyze_q34.outcomes), sustained close lift by 2 s, fall.
Decision test: protocol section 5 (orders rng 4001, stability bootstrap rng 4002).

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q40.py [--boot 10000]  ->  output/vla/q40/report/{report.md,summary.json}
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
ap.add_argument("--q", default=str(ROOT / "output/vla/q40"))
ap.add_argument("--out", default=None)
args = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q31b3 as B  # noqa: E402
import predictor_scoring as PS  # noqa: E402
sys.argv = _argv

Q = Path(args.q)
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
SEEDS = [13, 14, 15]
RUNS = [1, 2]
ENGS = ["mj", "is"]
CONDS = ["base", "c13", "o07", "co", "s06", "s085"]
CANDS = ["c13", "o07", "co", "s06", "s085"]
FAMILY = {"c13": "grip-old", "o07": "grip-old", "co": "grip-new", "s06": "arm-new", "s085": "arm-new"}
PRIOR_ADOPT = {"c13", "s06"}
N = 128
TOL = PS.TOL
GUARD = 0.02
PILOT = 256
COST = {"mj": 0.54, "is": 3.33}  # lane-seconds per episode, registered (Steps 36/37 lane logs)
CONTRASTS = [("c13", "o07"), ("c13", "base"), ("o07", "base"), ("co", "base"), ("co", "c13"), ("co", "o07"),
             ("s06", "base"), ("s085", "base")]
RUN_DIR = {"v17b": "2026-12-11_21-42-35_v17b_real", "v19c": "2026-12-16_18-44-33_v19c_topple35",
           "v15": "2026-12-11_14-03-05_v15_bodysafe", "v13": "2026-12-05_18-37-18_v13"}
EXPORT = {"v17b": "output/deploy/v17b5400", "v19c": "output/deploy/v19c6199", "v15": "v15_bodysafe/export",
          "v13": "2026-12-05_18-37-18_v13/export"}
SET = {"base": ("0.75", None), "c13": ("0.75", ("1.3", "1.0")), "o07": ("0.75", ("1.0", "0.7")),
       "co": ("0.75", ("1.3", "0.7")), "s06": ("0.6", None), "s085": ("0.85", None)}


def pols():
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
  ok = (RUN_DIR.get(p, "\0") in cmd) if e == "mj" else (EXPORT.get(p, "\0") in cmd)
  ok &= f"--speed {sp} " in cmd
  fl = ("--close_rate", "--open_rate") if e == "mj" else ("--grasp_close_rate", "--grasp_open_rate")
  ok &= (fl[0] not in cmd and fl[1] not in cmd) if rates is None else \
    (f"{fl[0]} {rates[0]} " in cmd and f"{fl[1]} {rates[1]} " in cmd)
  if e == "is":
    ok &= f"--init_from {Q.relative_to(ROOT) if Q.is_relative_to(ROOT) else Q}/full/v17b_mj_base_" in cmd
  return bool(ok)


def early_lift(raw, eng):
  """Sustained close lift by 2 s: 6 consecutive live samples within samples 0-99 with rise > 3 cm and d_g < 6 cm."""
  alive = raw["alive"]
  steps = np.minimum(alive.sum(0) - int(eng == "mj"), B.END)
  tick = np.arange(100)[:, None]
  live = tick < steps
  pos, dg = raw["obj_pos"][:100], raw["d_g"][:100]
  lift = (pos[..., 2] - raw["obj_pos"][0, :, 2] > .03) & (dg < .06) & live
  win = np.lib.stride_tricks.sliding_window_view(lift, 6, axis=0).all(-1)  # (95, N)
  return win.any(0)


def main():
  P = pols()
  OUT = Path(args.out or Q / "report")
  OUT.mkdir(parents=True, exist_ok=True)
  K = {"stable": {}, "early": {}, "fall": {}}  # [k][(p, e, c, sd)] -> (runs, objs, N)
  missing, bad = [], []
  for sd in SEEDS:
    plate = {o: np.load(Q / "full" / f"v17b_mj_base_{o}_s{sd}_r1_init.npz")["init_plate_pos"][:, :2] for o in OBJS}
    for p in P:
      for e in ENGS:
        for c in CONDS:
          arr = {k: np.full((len(RUNS), len(OBJS), N), np.nan) for k in K}
          for i, r in enumerate(RUNS):
            for j, o in enumerate(OBJS):
              f = Q / "full" / f"{p}_{e}_{c}_{o}_s{sd}_r{r}_trace.npz"
              if not f.exists():
                missing.append(f.name)
                continue
              if not cmd_ok(Path(str(f).replace("_trace.npz", ".log")), p, e, c):
                bad.append(f.name)
              raw = B.read_trace(f)
              sc = B.score(raw, e, plate[o])
              arr["stable"][i, j] = sc["stable"]
              arr["fall"][i, j] = sc["fall"]
              arr["early"][i, j] = early_lift(raw, e)
          for k in K:
            K[k][(p, e, c, sd)] = arr[k]
  S = {"policies": P, "missing": missing, "bad_cmd": bad, "rates": {}, "stats": {}, "hypotheses": {}, "decisions": {}}
  L = ["# Step 40: 2 × 2 grip design, new arm-speed candidates and the decision test of the agreement rule", "",
       f"Registered protocol: output/vla/q40/protocol.md. Policies {', '.join(P)}; seeds 13–15; 2 runs; 4 objects; pp; "
       f"95% paired layout bootstrap, seed-stratified, {args.boot} draws.", "",
       f"Validity: missing traces {len(missing)}; command lines not matching their setting {len(bad)}.", ""]
  if missing:
    L += ["**Missing traces: the registered analysis needs all of them.**", ""]

  rng = np.random.default_rng(4000)
  Bs = {sd: rng.integers(0, N, (args.boot, N)) for sd in SEEDS}

  def lay(k, p, e, c, sd):
    return np.nanmean(K[k][(p, e, c, sd)], (0, 1))

  def stat(fn):
    v = {sd: fn(sd) for sd in SEEDS}
    pt = float(np.mean([v[sd].mean() for sd in SEEDS]))
    bs = np.mean([v[sd][Bs[sd]].mean(1) for sd in SEEDS], 0)
    return pt, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

  def eff(k, p, e, a, b):
    return lambda sd: lay(k, p, e, a, sd) - lay(k, p, e, b, sd)

  def inter(k, p, e, sd):
    return lay(k, p, e, "co", sd) - lay(k, p, e, "c13", sd) - lay(k, p, e, "o07", sd) + lay(k, p, e, "base", sd)

  f_ = lambda r: f"{100 * r[0]:+.1f} [{100 * r[1][0]:+.1f}, {100 * r[1][1]:+.1f}]"  # noqa: E731
  for p in P:
    L += [f"## {p}", "", "| setting | stable MJ % | stable IS % | early lift MJ % | early lift IS % | fall MJ % | fall IS % |",
          "|---|---|---|---|---|---|---|"]
    for c in CONDS:
      rr = {(k, e): float(np.mean([lay(k, p, e, c, sd).mean() for sd in SEEDS])) for k in K for e in ENGS}
      S["rates"][f"{p}/{c}"] = {f"{k}/{e}": v for (k, e), v in rr.items()}
      L.append(f"| {c} | " + " | ".join(f"{100 * rr[(k, e)]:.1f}" for k in K for e in ENGS) + " |")
    L += ["", "| contrast | outcome | E MuJoCo | E Isaac | C = MJ − IS | per seed C |", "|---|---|---|---|---|---|"]
    for a, b in CONTRASTS:
      for k in (("stable", "early", "fall") if (a, b) == ("c13", "o07") else ("stable",)):
        em, ei = stat(eff(k, p, "mj", a, b)), stat(eff(k, p, "is", a, b))
        cc = stat(lambda sd: eff(k, p, "mj", a, b)(sd) - eff(k, p, "is", a, b)(sd))
        S["stats"][f"{p}/{k}/{a}-{b}"] = {"E_mj": em, "E_is": ei, "C": cc}
        per = ", ".join(f"s{sd} {100 * (eff(k, p, 'mj', a, b)(sd) - eff(k, p, 'is', a, b)(sd)).mean():+.1f}" for sd in SEEDS)
        L.append(f"| {a} − {b} | {k} | {f_(em)} | {f_(ei)} | {f_(cc)}{' *' if PS.flag(cc) else ''} | {per} |")
    im, ii = stat(lambda sd: inter("stable", p, "mj", sd)), stat(lambda sd: inter("stable", p, "is", sd))
    di = stat(lambda sd: inter("stable", p, "mj", sd) - inter("stable", p, "is", sd))
    S["stats"][f"{p}/stable/interaction"] = {"I_mj": im, "I_is": ii, "dI": di}
    L.append(f"| co − c13 − o07 + base (interaction) | stable | {f_(im)} | {f_(ii)} | {f_(di)}{' *' if PS.flag(di) else ''} | |")
    best = {e: max(CONDS[:4], key=lambda c: S["rates"][f"{p}/{c}"][f"stable/{e}"]) for e in ENGS}
    L += ["", "(* flagged: |estimate| ≥ 3 pp, interval excludes 0). Best of base/c13/o07/co: MuJoCo "
          f"{best['mj']}, Isaac {best['is']}. co beats both single changes: MuJoCo "
          f"{all(S['rates'][f'{p}/co']['stable/mj'] > S['rates'][f'{p}/{c}']['stable/mj'] for c in ('c13', 'o07'))}, Isaac "
          f"{all(S['rates'][f'{p}/co']['stable/is'] > S['rates'][f'{p}/{c}']['stable/is'] for c in ('c13', 'o07'))}.", ""]

  st = S["stats"]
  neg = lambda r: bool(PS.flag(r) and r[0] < 0)  # noqa: E731
  H = {"H1": {"per_policy": {p: st[f"{p}/stable/c13-o07"]["C"] for p in P}}}
  H["H1"]["n_flagged_negative"] = sum(neg(v) for v in H["H1"]["per_policy"].values())
  H["H1"]["pass"] = H["H1"]["n_flagged_negative"] >= 3
  H["H2"] = {"per_policy": {p: st[f"{p}/stable/interaction"]["dI"] for p in P}}
  H["H2"]["n_flagged"] = sum(PS.flag(v) for v in H["H2"]["per_policy"].values())
  H["H3"] = {"per_policy": {p: st[f"{p}/early/c13-o07"]["C"] for p in P}}
  H["H3"]["n_flagged_negative"] = sum(neg(v) for v in H["H3"]["per_policy"].values())
  H["H3"]["pass"] = H["H3"]["n_flagged_negative"] >= 3
  H["H4"] = {f"{p}/{c}": st[f"{p}/stable/{c}-base"]["C"] for p in P for c in ("s06", "s085")}
  H["H4_n_flagged"] = sum(PS.flag(v) for v in H["H4"].values())
  S["hypotheses"] = H
  L += ["## Registered tests", ""]
  for hk in ("H1", "H2", "H3"):
    v = H[hk]
    L.append(f"- {hk}: " + "; ".join(f"{p} {f_(r)}" for p, r in v["per_policy"].items()) + " — " +
             "; ".join(f"{kk} {vv}" for kk, vv in v.items() if kk != "per_policy"))
  L.append("- H4: " + "; ".join(f"{k} {f_(r)}{' *' if PS.flag(r) else ''}" for k, r in H["H4"].items()) +
           f" — flagged {H['H4_n_flagged']} of {len(H['H4'])}")
  L.append("")

  # ---------------- decision test (protocol section 5) ----------------
  ro, rs = np.random.default_rng(4001), np.random.default_rng(4002)
  T = len(RUNS) * len(OBJS) * N
  gidx = np.tile(np.arange(N), len(RUNS) * len(OBJS))
  flat = lambda p, e, c, sd: K["stable"][(p, e, c, sd)].reshape(-1)  # noqa: E731

  def loss2(r, adopt):
    """r[e] = (base, cand) rates; loss of the choice = larger shortfall to each engine's better option."""
    k = int(adopt)
    return max(max(r[e]) - r[e][k] for e in ENGS)

  def mm_adopt(r):
    return loss2(r, True) < loss2(r, False)

  def per_layout(x, mask):
    return np.bincount(gidx, weights=x * mask, minlength=N), np.bincount(gidx, weights=mask.astype(float), minlength=N)

  full = np.ones(T, bool)
  c_full = {e: 2 * T * COST[e] / 60 for e in ENGS}
  c_pilot = 2 * (T * COST["mj"] + PILOT * COST["is"]) / 60
  c_esc = 2 * (T - PILOT) * COST["is"] / 60
  names = ["agree_pilot", "keep_base", "prior", "mj_only", "is_only", "agree_full", "minimax_full", "minimax_pilot",
           "adaptive39"]
  drows = []
  for p in P:
    for cand in CANDS:
      allr = {e: [np.mean([flat(p, e, c, sd).mean() for sd in SEEDS]) for c in ("base", cand)] for e in ENGS}
      qual_dec = bool(min(allr[e][1] - allr[e][0] for e in ENGS) >= GUARD)
      folds = []
      for s_sel in SEEDS:
        ev = [s for s in SEEDS if s != s_sel]
        ref = {e: [float(np.mean([flat(p, e, c, s).mean() for s in ev])) for c in ("base", cand)] for e in ENGS}
        worst = min(ref[e][1] - ref[e][0] for e in ENGS)

        def score(adopt):
          return dict(loss=loss2(ref, adopt), harmful=bool(adopt and worst <= -GUARD), missed=bool(not adopt and worst >= GUARD),
                      adopt=bool(adopt))
        sel = {e: [float(flat(p, e, c, s_sel).mean()) for c in ("base", cand)] for e in ENGS}
        res = {"keep_base": dict(score(False), cost=0.0), "prior": dict(score(cand in PRIOR_ADOPT), cost=0.0),
               "mj_only": dict(score(sel["mj"][1] > sel["mj"][0]), cost=c_full["mj"]),
               "is_only": dict(score(sel["is"][1] > sel["is"][0]), cost=c_full["is"]),
               "agree_full": dict(score(all(sel[e][1] > sel[e][0] for e in ENGS)), cost=c_full["mj"] + c_full["is"]),
               "minimax_full": dict(score(mm_adopt(sel)), cost=c_full["mj"] + c_full["is"])}
        acc = {q: [] for q in ("agree_pilot", "minimax_pilot", "adaptive39")}
        esc_n = 0
        xb = {e: flat(p, e, "base", s_sel) for e in ENGS}
        xc = {e: flat(p, e, cand, s_sel) for e in ENGS}
        for _ in range(args.orders):
          m = np.argsort(np.argsort(ro.random(T))) < PILOT
          Bt = rs.integers(0, N, (args.stab, N))
          sums = {"mj": np.zeros((2, N)), "is": np.zeros((2, N))}
          cnts = {"mj": np.zeros((2, N)), "is": np.zeros((2, N))}
          for k, x in enumerate((xb, xc)):
            sums["mj"][k], cnts["mj"][k] = per_layout(x["mj"], full)
            sums["is"][k], cnts["is"][k] = per_layout(x["is"], m)
          rp = {e: (sums[e].sum(1) / cnts[e].sum(1)).tolist() for e in ENGS}
          acc["agree_pilot"].append(dict(score(all(rp[e][1] > rp[e][0] for e in ENGS)), cost=c_pilot))
          acc["minimax_pilot"].append(dict(score(mm_adopt(rp)), cost=c_pilot))

          def pick_stab():
            r = {e: (sums[e].sum(1) / cnts[e].sum(1)).tolist() for e in ENGS}
            a0 = mm_adopt(r)
            rb = {e: sums[e][:, Bt].sum(2) / np.maximum(cnts[e][:, Bt].sum(2), 1) for e in ENGS}  # (2, D)
            la = np.max([np.maximum(rb[e][0], rb[e][1]) - rb[e][1] for e in ENGS], 0)
            lk = np.max([np.maximum(rb[e][0], rb[e][1]) - rb[e][0] for e in ENGS], 0)
            return a0, float(((la < lk) == a0).mean())
          a0, stab = pick_stab()
          cost = c_pilot
          if stab < 0.9:
            esc_n += 1
            cost += c_esc
            for k, x in enumerate((xb, xc)):
              sums["is"][k], cnts["is"][k] = per_layout(x["is"], full)
            a0, stab = pick_stab()
            if stab < 0.9:
              a0 = False
          acc["adaptive39"].append(dict(score(a0), cost=cost))
        for q, v in acc.items():
          res[q] = {kk: float(np.mean([float(x[kk]) for x in v])) for kk in ("loss", "harmful", "missed", "adopt", "cost")}
        res["adaptive39"]["escalated"] = esc_n / args.orders
        folds.append(dict(sel=s_sel, ref=ref, qual_row=bool(worst >= GUARD), procs=res))
      drows.append(dict(policy=p, cand=cand, family=FAMILY[cand], qualifying=qual_dec, all_rates=allr, folds=folds,
                        mean={q: {kk: float(np.mean([float(f["procs"][q][kk]) for f in folds]))
                                  for kk in ("loss", "harmful", "missed", "adopt", "cost")} for q in names}))
  S["decisions"]["rows"] = drows

  def agg(rows, q, kk):
    return float(np.mean([r["mean"][q][kk] for r in rows])) if rows else float("nan")
  summ = {q: {kk: agg(drows, q, kk) for kk in ("loss", "harmful", "missed", "adopt", "cost")} for q in names}
  S["decisions"]["mean"] = summ
  n_qual = sum(r["qualifying"] for r in drows)
  qrows = [f for r in drows for f in r["folds"] if f["qual_row"]]
  miss_q = float(np.mean([f["procs"]["agree_pilot"]["missed"] for f in qrows])) if qrows else float("nan")
  a, mf, kb = summ["agree_pilot"], summ["minimax_full"], summ["keep_base"]
  V = dict(a_loss=bool(a["loss"] <= mf["loss"] + 0.005), b_cost=bool(a["cost"] <= 0.6 * summ["agree_full"]["cost"]),
           c_harm=bool(a["harmful"] <= mf["harmful"] + 1e-9), d_beats_keep=bool(a["loss"] < kb["loss"]),
           e_missed=(bool(miss_q <= 0.5) if qrows else None), qualifying_decisions=n_qual, qualifying_rows=len(qrows),
           missed_share_on_qualifying_rows=miss_q)
  V["verdict"] = ("inconclusive (fewer than 3 qualifying decisions)" if n_qual < 3 else
                  ("useful" if all(V[k] for k in ("a_loss", "b_cost", "c_harm", "d_beats_keep", "e_missed")) else "not useful"))
  ex = [r for r in drows if not (r["policy"] == "v17b" and r["cand"] == "s06")]
  V["adv_over_keep_pp"] = 100 * (kb["loss"] - a["loss"])
  V["adv_over_keep_excl_v17b_s06_pp"] = 100 * (agg(ex, "keep_base", "loss") - agg(ex, "agree_pilot", "loss"))
  V["adv_by_family_pp"] = {fam: 100 * (agg([r for r in drows if r["family"] == fam], "keep_base", "loss") -
                                       agg([r for r in drows if r["family"] == fam], "agree_pilot", "loss"))
                           for fam in ("grip-old", "grip-new", "arm-new")}
  S["decisions"]["verdict"] = V
  L += ["## Decision test (protocol section 5; 20 adopt-or-keep decisions, 3 folds each)", "",
        "| policy | candidate | qualifying (3 seeds, both engines ≥ +2 pp) | MJ base→cand % | IS base→cand % | " +
        " | ".join(f"{q} loss (adopt)" for q in names[:3] + ["agree_full", "minimax_full", "adaptive39"]) + " |",
        "|---" * 11 + "|"]
  for r in drows:
    ar = r["all_rates"]
    L.append(f"| {r['policy']} | {r['cand']} | {'yes' if r['qualifying'] else 'no'} | {100 * ar['mj'][0]:.1f}→{100 * ar['mj'][1]:.1f} | "
             f"{100 * ar['is'][0]:.1f}→{100 * ar['is'][1]:.1f} | " +
             " | ".join(f"{100 * r['mean'][q]['loss']:.2f} ({100 * r['mean'][q]['adopt']:.0f}%)"
                        for q in names[:3] + ["agree_full", "minimax_full", "adaptive39"]) + " |")
  L += ["", "| procedure | mean loss pp | harmful adoptions | missed improvements | adopts | lane-min per decision |",
        "|---|---|---|---|---|---|"]
  for q in names:
    v = summ[q]
    L.append(f"| {q} | {100 * v['loss']:.2f} | {v['harmful']:.3f} | {v['missed']:.3f} | {v['adopt']:.2f} | {v['cost']:.0f} |")
  L += ["", "Verdict for agree_pilot: " + ", ".join(f"{k} {v}" for k, v in V.items()), ""]
  (OUT / "report.md").write_text("\n".join(L) + "\n")
  (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=float))
  print("\n".join(L))


if __name__ == "__main__":
  main()
