"""Budget curve (offline, CPU, exploratory): how many episodes does a two-engine decision need?
Design fixed before running: NOTES.md #budget-dec21. No new simulation; reuses Steps 35A2, 36 and 37 full-feedback traces.

Family A (one decision family, six layout seeds): v17b 5400, settings base / o07 / c13, full feedback, seeds 5-10
(35A2 s5-6 runs 1-3, 36 s7-8 runs 1-3, 37 s9-10 runs 1-2). Leave one seed out: the pilot draws from one seed, the
reference pools the other five (seeds weighted equally, mean over runs and objects).
Family B (Step 37's eight items: v17b and V19c; o07, c13, slow vs base; c13 vs o07), seeds 9 and 10: the pilot draws from
one seed and the reference is the other seed in full. The pilot at the full seed gives the split-half ceiling.

An episode is one (layout, object, run) of the pilot seed. A pilot of n episodes per setting per engine uses the same
episodes for every setting; the Isaac episodes are a subset of the MuJoCo ones. Allocations: symmetric (n_MJ = n_IS = n)
and MuJoCo-heavy (n_MJ = 1024, n_IS = n). 600 random draws per pilot seed, allocation and n (default_rng(3800)).
E = mean(a - b) per engine, C = E_MJ - E_IS. Standard errors are cluster-robust over layout index (objects and runs of
one layout share a start), seed-stratified for pooled references. Flagged: |C| >= 3 pp and |C| > 1.96 SE (normal
approximation; the registered Step 37 analysis used a layout bootstrap). Flip: flagged and opposite engine point signs.
Selection (family A): choose one of the three settings from the pilot by a rule, then score it by its larger shortfall to
the best setting in each engine of the reference. Ties keep the incumbent (order base, o07, c13).
Cost: lane-seconds per episode per engine from the Step 36 and 37 lane logs (median full job / 128 episodes).
Outcome: common stable finish (analyze_q34.outcomes).

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q38_budget.py  ->  output/vla/q38_budget/{report.md,summary.json}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--draws", type=int, default=600)
ap.add_argument("--out", default=str(ROOT / "output/vla/q38_budget"))
args = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q34 as Q4  # noqa: E402
sys.argv = _argv

V = ROOT / "output/vla"
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
ENGS = ["mj", "is"]
N = 128
TOL = 0.03
Z = 1.959964
NS = [32, 64, 128, 256, 512, 1024]
N_MJ_HEAVY = 1024
A_SEEDS = [5, 6, 7, 8, 9, 10]
A_SETS = ["base", "o07", "c13"]  # incumbent first: ties keep it
A_CON = [("c13", "o07"), ("c13", "base"), ("o07", "base")]
B_POLS = ["v17b", "v19c"]
B_CON = [("o07", "base"), ("c13", "base"), ("slow", "base"), ("c13", "o07")]


def a_path(e, c, o, sd, r):
  if sd in (5, 6):
    return V / "q35/a2" / f"{e}_{c}_{o}_s{sd}_r{r}_trace.npz"
  if sd in (7, 8):
    return V / "q36/full" / f"{e}_{c}_{o}_s{sd}_r{r}_trace.npz"
  return V / "q37/full" / f"v17b_{e}_{c}_{o}_s{sd}_r{r}_trace.npz"


def plate(o, sd):
  f = {5: "q35/a2/", 6: "q35/a2/", 7: "q36/full/", 8: "q36/full/"}.get(sd, "q37/full/v17b_")
  return np.load(V / f"{f}mj_base_{o}_s{sd}_r1_init.npz")["init_plate_pos"][:, :2]


def runs(sd):
  return 2 if sd in (9, 10) else 3


def load():
  """Y[(pol, e, c, sd)] -> (R*4*N,) stable labels ordered (run, object, layout); also layout index per episode."""
  Y = {}
  for sd in A_SEEDS:
    for e in ENGS:
      for c in A_SETS:
        Y[("v17b", e, c, sd)] = np.concatenate([Q4.outcomes(a_path(e, c, o, sd, r), e, plate(o, sd))[0]["stable"]
                                                for r in range(1, runs(sd) + 1) for o in OBJS]).astype(float)
  for sd in (9, 10):
    for p in B_POLS:
      for e in ENGS:
        for c in ("base", "o07", "c13", "slow"):
          if (p, e, c, sd) in Y:
            continue
          Y[(p, e, c, sd)] = np.concatenate([Q4.outcomes(V / "q37/full" / f"{p}_{e}_{c}_{o}_s{sd}_r{r}_trace.npz", e,
                                                         plate(o, sd))[0]["stable"]
                                             for r in (1, 2) for o in OBJS]).astype(float)
  return Y


def lay_idx(sd):
  return np.tile(np.arange(N), runs(sd) * len(OBJS))


def onehot(sd):
  g = lay_idx(sd)
  M = np.zeros((g.size, N))
  M[np.arange(g.size), g] = 1.0
  return M


def full_C(Y, p, a, b, sd):
  """Point E_MJ, E_IS, C and cluster-robust SE of C over the whole seed (paired across engines)."""
  dm = Y[(p, "mj", a, sd)] - Y[(p, "mj", b, sd)]
  di = Y[(p, "is", a, sd)] - Y[(p, "is", b, sd)]
  n = dm.size
  u = ((dm - dm.mean()) - (di - di.mean())) / n
  se = float(np.sqrt(((u @ onehot(sd)) ** 2).sum()))
  return float(dm.mean()), float(di.mean()), float(dm.mean() - di.mean()), se


def pooled_ref(Y, p, a, b, seeds):
  v = np.array([full_C(Y, p, a, b, sd) for sd in seeds])
  return dict(E_mj=float(v[:, 0].mean()), E_is=float(v[:, 1].mean()), C=float(v[:, 2].mean()),
              se=float(np.sqrt((v[:, 3] ** 2).sum()) / len(seeds)))


def flagged(c, se):
  return (np.abs(c) >= TOL) & (np.abs(c) > Z * se)


def pilot(Y, p, a, b, sd, perm_rank, n_mj, n_is, M):
  """Per draw: E_MJ, E_IS, C, SE from the first n_mj / n_is episodes of each random order."""
  A = (perm_rank < n_mj).astype(float)
  B = (perm_rank < n_is).astype(float)
  dm = Y[(p, "mj", a, sd)] - Y[(p, "mj", b, sd)]
  di = Y[(p, "is", a, sd)] - Y[(p, "is", b, sd)]
  em = (A * dm).sum(1) / n_mj
  ei = (B * di).sum(1) / n_is
  u = A * (dm[None] - em[:, None]) / n_mj - B * (di[None] - ei[:, None]) / n_is
  se = np.sqrt(((u @ M) ** 2).sum(1))
  return em, ei, em - ei, se


def rates(Y, p, c, sd, perm_rank, n, e):
  m = (perm_rank < n).astype(float)
  return (m * Y[(p, e, c, sd)]).sum(1) / n


def shortfall(R):
  """R[e] -> (K,) rates per setting; worst shortfall to each engine's best, per setting."""
  return np.max([R[e].max() - R[e] for e in ENGS], 0)


def choose(m, rule):
  """m[e] -> (D, K) pilot rates; returns (D,) index; argmax/argmin pick the first (incumbent-first order) on ties."""
  if rule == "mj_best":
    return m["mj"].argmax(1)
  if rule == "is_best":
    return m["is"].argmax(1)
  if rule == "mean_best":
    return (m["mj"] + m["is"]).argmax(1)
  sf = np.max([m[e].max(1, keepdims=True) - m[e] for e in ENGS], 0)  # minimax shortfall
  return sf.argmin(1)


def job_costs():
  dur = {"mj": [], "is": []}
  for q in ("q36", "q37"):
    for lf in sorted((V / q).glob("lane_*.log")):
      rows = [ln.split() for ln in lf.read_text().splitlines() if ln.strip()]
      ts = []
      for t in rows:
        h, mi, s = map(int, t[0].split(":"))
        ts.append(h * 3600 + mi * 60 + s)
      for i in range(len(rows) - 1):
        t = rows[i]
        if "done" in t or t[3] != "full":
          continue
        e = next((x for x in t if x in ENGS), None)
        d = (ts[i + 1] - ts[i]) % 86400
        if e:
          dur[e].append(d)
  return {e: float(np.median(v)) / N for e, v in dur.items()}, {e: len(v) for e, v in dur.items()}


def main():
  OUT = Path(args.out)
  OUT.mkdir(parents=True, exist_ok=True)
  cache = OUT / "labels.npz"
  if cache.exists():
    z = np.load(cache)
    Y = {tuple(k.split("|")[:3]) + (int(k.split("|")[3]),): z[k] for k in z.files}
  else:
    Y = load()
    np.savez_compressed(cache, **{"|".join(map(str, k)): v for k, v in Y.items()})
  cost, njobs = job_costs()
  rng = np.random.default_rng(3800)
  D = args.draws
  S = {"cost_s_per_episode": cost, "jobs": njobs, "A": {}, "B": {}}
  pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
  L = ["# Budget curve: how many episodes does a two-engine decision need? (offline, exploratory)", "",
       "Design: NOTES.md #budget-dec21 and the docstring of scripts/vla/q24/analyze_q38_budget.py. Stable finish. "
       f"{D} random pilots per seed, allocation and budget. Normal-approximation flags with layout-clustered SEs.", "",
       f"Cost from lane logs (median full job / 128): MuJoCo {cost['mj']:.2f} s, Isaac {cost['is']:.2f} s per episode "
       f"(ratio {cost['is'] / cost['mj']:.1f}; {njobs['mj']} / {njobs['is']} jobs). Two lanes share each GPU.", ""]

  def minutes(k, n_mj, n_is):
    return k * (n_mj * cost["mj"] + n_is * cost["is"]) / 60

  # ---------------- family A ----------------
  rules = ["mj_best", "is_best", "mean_best", "minimax"]
  allocs = {"symmetric": lambda n: (n, n), "mj_heavy": lambda n: (N_MJ_HEAVY, n)}
  res = {al: {n: {"sign_both": {}, "flag": {}, "flag_agree": {}, "loss": {r: [] for r in rules}} for n in NS} for al in allocs}
  refs, fixed = {}, {c: [] for c in A_SETS}
  for sd in A_SEEDS:
    others = [s for s in A_SEEDS if s != sd]
    refs[sd] = {f"{a}-{b}": pooled_ref(Y, "v17b", a, b, others) for a, b in A_CON}
    R = {e: np.array([np.mean([Y[("v17b", e, c, s)].mean() for s in others]) for c in A_SETS]) for e in ENGS}
    sf = shortfall(R)
    for k, c in enumerate(A_SETS):
      fixed[c].append(sf[k])
    T = runs(sd) * len(OBJS) * N
    M = onehot(sd)
    rank = np.argsort(np.argsort(rng.random((D, T)), 1), 1)
    for al, f in allocs.items():
      for n in NS:
        n_mj, n_is = f(n)
        cell = res[al][n]
        for a, b in A_CON:
          key = f"{a}-{b}"
          rf = refs[sd][key]
          em, ei, c, se = pilot(Y, "v17b", a, b, sd, rank, n_mj, n_is, M)
          rflag = bool(flagged(np.array(rf["C"]), np.array(rf["se"])))
          ok = (np.sign(em) == np.sign(rf["E_mj"])) & (np.sign(ei) == np.sign(rf["E_is"]))
          cell["sign_both"].setdefault(key, []).append(ok.mean())
          cell["flag"].setdefault(key, []).append(flagged(c, se).mean())
          cell["flag_agree"].setdefault(key, []).append((flagged(c, se) == rflag).mean())
        m = {e: np.stack([rates(Y, "v17b", cc, sd, rank, n_mj if e == "mj" else n_is, e) for cc in A_SETS], 1) for e in ENGS}
        for r in rules:
          cell["loss"][r].append(sf[choose(m, r)].mean())
  ref_avg = {key: {k: float(np.mean([refs[sd][key][k] for sd in A_SEEDS])) for k in ("E_mj", "E_is", "C", "se")}
             for key in refs[5]}
  ref_flags = {key: [bool(flagged(np.array(refs[sd][key]["C"]), np.array(refs[sd][key]["se"]))) for sd in A_SEEDS]
               for key in ref_avg}
  S["A"]["reference"] = ref_avg
  S["A"]["reference_flags_by_heldout_seed"] = ref_flags
  S["A"]["fixed_choice_worst_loss"] = {c: float(np.mean(v)) for c, v in fixed.items()}
  L += ["## Family A: v17b base / o07 / c13, leave one of six seeds out", "",
        "Reference (other five seeds; mean over the six held-out choices), pp:", "",
        "| contrast | E MuJoCo | E Isaac | C | SE of C | flagged in references |", "|---|---|---|---|---|---|"]
  for key, v in ref_avg.items():
    L.append(f"| {key} | {100 * v['E_mj']:+.2f} | {100 * v['E_is']:+.2f} | {100 * v['C']:+.2f} | {100 * v['se']:.2f} | "
             f"{sum(ref_flags[key])}/6 |")
  L += ["", "Fixed choice, larger shortfall to each engine's best in the reference (pp): " +
        ", ".join(f"{c} {100 * np.mean(v):.2f}" for c, v in fixed.items()) + ".", ""]
  for al in allocs:
    title = "symmetric (same n in both engines)" if al == "symmetric" else f"MuJoCo-heavy (MuJoCo {N_MJ_HEAVY}, Isaac n)"
    L += [f"### {title}", "",
          "| n per setting per engine | lane-min for 3 settings | both engine signs right, c13−o07 / c13−base / o07−base | "
          "flags c13−o07 | flag agrees with reference (mean of 3) | worst loss pp: MJ-best / IS-best / mean-best / "
          "minimax |", "|---|---|---|---|---|---|"]
    S["A"][al] = {}
    for n in NS:
      cell = res[al][n]
      n_mj, n_is = allocs[al](n)
      sg = {k: float(np.mean(v)) for k, v in cell["sign_both"].items()}
      fl = {k: float(np.mean(v)) for k, v in cell["flag"].items()}
      fa = float(np.mean([np.mean(v) for v in cell["flag_agree"].values()]))
      lo = {r: float(np.mean(v)) for r, v in cell["loss"].items()}
      S["A"][al][n] = dict(minutes=minutes(3, n_mj, n_is), sign_both=sg, flag=fl, flag_agree=fa, loss=lo)
      L.append(f"| {n} | {minutes(3, n_mj, n_is):.0f} | " + " / ".join(pct(sg[f'{a}-{b}']) for a, b in A_CON) +
               f" | {pct(fl['c13-o07'])} | {pct(fa)} | " + " / ".join(f"{100 * lo[r]:.2f}" for r in rules) + " |")
    L.append("")
  L += ["Step 37 used 2,048 episodes per setting per engine (two seeds); one seed holds 1,536 (seeds 5–8) or 1,024 "
        "(9–10), so 1,024 is the largest pilot here.", ""]

  # ---------------- family B ----------------
  items = [(p, a, b) for p in B_POLS for a, b in B_CON]
  rows = {n: {"agree": [], "sign": [], "flips": [], "caught": []} for n in NS}
  ceil = {}
  for sd in (9, 10):
    o_sd = 10 if sd == 9 else 9
    M = onehot(sd)
    T = 2 * len(OBJS) * N
    rank = np.argsort(np.argsort(rng.random((D, T)), 1), 1)
    rf = {it: pooled_ref(Y, it[0], it[1], it[2], [o_sd]) for it in items}
    rfl = {it: bool(flagged(np.array(rf[it]["C"]), np.array(rf[it]["se"]))) for it in items}
    rflip = {it: rfl[it] and np.sign(rf[it]["E_mj"]) != np.sign(rf[it]["E_is"]) for it in items}
    pf = {it: pooled_ref(Y, it[0], it[1], it[2], [sd]) for it in items}
    ceil[sd] = dict(agree=sum(bool(flagged(np.array(pf[it]["C"]), np.array(pf[it]["se"]))) == rfl[it] for it in items),
                    ref_flags=sum(rfl.values()), ref_flips=sum(rflip.values()),
                    pilot_flags=sum(bool(flagged(np.array(pf[it]["C"]), np.array(pf[it]["se"]))) for it in items))
    for n in NS:
      ag, sg, cg = np.zeros(D), np.zeros(D), np.zeros(D)
      for it in items:
        em, ei, c, se = pilot(Y, it[0], it[1], it[2], sd, rank, n, n, M)
        f = flagged(c, se)
        ag += f == rfl[it]
        sg += (np.sign(em) == np.sign(rf[it]["E_mj"])) & (np.sign(ei) == np.sign(rf[it]["E_is"]))
        if rflip[it]:
          cg += f
      rows[n]["agree"].append(ag.mean())
      rows[n]["sign"].append(sg.mean())
      rows[n]["flips"].append(sum(rflip.values()))
      rows[n]["caught"].append(cg.mean())
  S["B"] = {"ceiling_full_seed_vs_other_seed": ceil,
            "by_n": {n: {k: [float(x) for x in v] for k, v in r.items()} for n, r in rows.items()}}
  L += ["## Family B: Step 37's eight items, pilot from one seed, reference = the other seed", "",
        "Split-half ceiling (pilot = the whole seed, 1,024 episodes): " + "; ".join(
          f"pilot seed {sd}: flags agree {c['agree']}/8 (pilot flags {c['pilot_flags']}, reference flags {c['ref_flags']}, "
          f"reference flips {c['ref_flips']})" for sd, c in ceil.items()) + ".", "",
        "| n per setting per engine | lane-min per setting (both engines) | flag agreement of 8 (pilot seed 9 / 10) | "
        "both engine signs right of 8 | reference flips caught |", "|---|---|---|---|---|"]
  for n in NS:
    r = rows[n]
    L.append(f"| {n} | {minutes(1, n, n):.0f} | {r['agree'][0]:.1f} / {r['agree'][1]:.1f} | {r['sign'][0]:.1f} / "
             f"{r['sign'][1]:.1f} | {r['caught'][0]:.2f}/{r['flips'][0]} / {r['caught'][1]:.2f}/{r['flips'][1]} |")
  L.append("")

  # ---------------- closed form ----------------
  sd2 = []
  for sd in A_SEEDS:
    for a, b in A_CON:
      dm = Y[("v17b", "mj", a, sd)] - Y[("v17b", "mj", b, sd)]
      di = Y[("v17b", "is", a, sd)] - Y[("v17b", "is", b, sd)]
      _, _, _, se = full_C(Y, "v17b", a, b, sd)
      sd2.append((se * np.sqrt(dm.size)) ** 2)  # clustered variance per episode of the paired C contrast
  s2 = float(np.mean(sd2))
  S["closed_form"] = {"var_per_episode": s2, "n_80pct_power": {}}
  L += ["## Closed form (normal approximation, 80% power, two-sided 5%)", "",
        f"Clustered variance per episode of the paired C contrast, family A mean: {s2:.3f} (SD {np.sqrt(s2):.2f}). "
        "Episodes per setting per engine needed to detect a cross-engine difference of size Δ:", "",
        "| Δ (pp) | n per setting per engine | lane-min for a two-setting comparison |", "|---|---|---|"]
  for dlt in (3, 5, 8, 10):
    n = int(np.ceil((Z + 0.841621) ** 2 * s2 / (dlt / 100) ** 2))
    S["closed_form"]["n_80pct_power"][dlt] = n
    L.append(f"| {dlt} | {n} | {minutes(2, n, n):.0f} |")
  L += ["", "Caveats: one task, two related policies, one decision family in A; overlapping references across held-out "
        "seeds; normal-approximation flags; costs at the observed two-lanes-per-GPU utilisation.", ""]
  (OUT / "report.md").write_text("\n".join(L) + "\n")
  (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=float))
  print("\n".join(L))


if __name__ == "__main__":
  main()
