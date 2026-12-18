"""Step 31A live test analysis: task-done hold on both frozen experts (look_raise_abs, fresh seeds 11100-11107, 3 reps).

Pre-registered in NOTES.md (anchor step31a-live), written before any result. Unit: layout (instruction pair), repeats
averaged first, 95% CIs from a layout bootstrap (10,000 resamples, seed 0). Simulator state is used for scoring only.
H1 (primary, reference system): v17b_h - v17b_n both kept. ADOPT the hold for the reference system if the point >= 0,
    the CI lower bound > -5 pp, total falls do not rise (point <= 0) and the protocol checks pass.
H2 (secondary): v19c_h - v19c_n both kept (does the hold recover V19c's late falls?), descriptive.
H3 (decision-relevant): v19c_h - v17b_h both kept. V19c becomes eligible again for the robustness checks only if the CI
    lower bound > 0 and the Phase 4 guards hold (both strict lower > -5 pp, falls <= +2 pp, pre-handoff >1 cm <= +2 pp).
M  (all repeats): placed ever, kept, placed-then-lost with / without a fall, falls with / without a prior success,
    trigger firings (placed / never placed), latency from the first true success.
Writes output/vla/q31a/report.md.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_q30i import boot, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "output/vla/q31a"
SEEDS, REPS = tuple(range(11100, 11108)), (0, 1, 2)
ARMS = ("v17b_n", "v17b_h", "v19c_n", "v19c_h")
DT = 0.02


def main():
  rng = np.random.default_rng(0)
  D, J, missing = {}, {}, []
  for arm in ARMS:
    for s in SEEDS:
      for r in REPS:
        f = R / f"{arm}_{s}_r{r}.json"
        if not f.exists():
          missing.append(f.stem); continue
        J[(arm, s, r)] = json.loads(f.read_text())
        D[(arm, s, r)] = metrics(J[(arm, s, r)])
  seeds = [s for s in SEEDS if all((a, s, r) in D for a in ARMS for r in REPS)]
  L = ["# Step 31A live test: task-done hold on v17b and V19c (look_raise_abs)", "",
       f"Fresh seeds {SEEDS[0]}-{SEEDS[-1]} (complete: {len(seeds)}), timing q28, --noise, 3 repeats per arm. "
       "Protocol: NOTES.md step31a-live. Simulator state is used for scoring only.", ""]
  if missing:
    L += [f"MISSING runs ({len(missing)}): {missing[:12]}{' ...' if len(missing) > 12 else ''}", ""]
  L += ["## Protocol checks", "", "| arm | runs | drive before 1st decision | stale releases | rule | export | done hold | check |",
        "|---|---|---|---|---|---|---|---|"]
  proto = {}
  for arm in ARMS:
    ks = [k for k in J if k[0] == arm]
    if not ks:
      continue
    au = [J[k]["summary"]["timing_audit"] for k in ks]
    pre = np.concatenate([a["drive_pre"] for a in au])
    rs = int(sum(sum(a["releases_stale"]) for a in au))
    rules = Counter(J[k]["summary"].get("rule") for k in ks)
    exps = Counter(Path(str(J[k]["summary"].get("export", "?"))).name for k in ks)
    hold = Counter("done_hold" in J[k]["summary"] for k in ks)
    want_exp = {"v17b": "v17b5400", "v19c": "v19c6199"}[arm.split("_")[0]]
    ok = (bool((pre == 0).all()) and rs == 0 and set(rules) == {"abs"} and set(exps) == {want_exp}
          and set(hold) == {arm.endswith("_h")})
    proto[arm] = ok
    L.append(f"| {arm} | {len(ks)} | {pre.sum():.0f} | {rs} | {dict(rules)} | {dict(exps)} | {dict(hold)} | "
             f"{'PASS' if ok else 'FAIL'} |")
  L.append("")
  if not seeds:
    (R / "report.md").write_text("\n".join(L) + "\n"); print("\n".join(L)); return

  def per_request(arm, key):
    return np.stack([np.nanmean(np.stack([D[(arm, s, r)][key] for r in REPS]), 0) for s in seeds])

  def both(arm, key="kept"):
    return np.stack([np.nanmean([D[(arm, s, r)][key].reshape(32, 2).min(1) for r in REPS], 0) for s in seeds])

  fmt = lambda x: f"{x[0]:+.1%} [{x[1]:+.1%}, {x[2]:+.1%}]"  # noqa: E731
  d_both = lambda a, b, k="kept": boot((both(a, k) - both(b, k)).reshape(-1), rng)  # noqa: E731
  d_req = lambda a, b, k="kept": boot((per_request(a, k) - per_request(b, k)).reshape(-1, 2).mean(1), rng)  # noqa: E731

  n_req = 64 * len(seeds)
  L += [f"## Outcomes ({n_req} requests, {n_req // 2} layouts per arm, means over 3 repeats)", "",
        "| arm | both kept | both strict | kept | abstained | wrong first lift | other moved | fell | pre-handoff >1 cm |",
        "|---|---|---|---|---|---|---|---|---|"]
  for arm in ARMS:
    pr = lambda k: np.nanmean(per_request(arm, k))  # noqa: E731
    L.append(f"| {arm} | **{both(arm).mean():.1%}** | {both(arm, 'strict').mean():.1%} | {pr('kept'):.1%} | "
             f"{pr('abst'):.1%} | {pr('wrong'):.1%} | {pr('moved'):.1%} | {pr('fell'):.1%} | {pr('pre1'):.1%} |")
  L.append("")
  # mechanism counts over all repeats
  L += ["## M: placements, late falls and trigger (all repeats, counts of request outcomes)", "",
        "| arm | requests | placed ever | kept at end | placed, lost with fall | placed, lost without fall | "
        "falls without prior success | trigger fired: placed / never placed | latency p50 / p90 s | placed, not fired |",
        "|---|---|---|---|---|---|---|---|---|---|"]
  for arm in ARMS:
    c = Counter(); lat = []
    for s in seeds:
      for r in REPS:
        for e in J[(arm, s, r)]["episodes"]:
          c["n"] += 1; pl, k, f = e["placed_ever"], e["success"], e["fell"]
          c["pl"] += pl; c["k"] += k; c["lf"] += pl and not k and f; c["lnf"] += pl and not k and not f
          c["ef"] += f and not pl
          ds = e.get("done_step", -1)
          if ds >= 0:
            c["fp" if pl else "fn"] += 1
            if pl:
              lat.append((ds - (round(e["t_success"] / DT) - 1)) * DT)
          elif pl and "done_step" in e:
            c["miss"] += 1
    ls = f"{np.median(lat):.2f} / {np.percentile(lat, 90):.2f}" if lat else "-"
    L.append(f"| {arm} | {c['n']} | {c['pl']} | {c['k']} | {c['lf']} | {c['lnf']} | {c['ef']} | {c['fp']} / {c['fn']} | "
             f"{ls} | {c['miss']} |")
  L.append("")
  # H1
  h1 = d_both("v17b_h", "v17b_n"); f1 = d_req("v17b_h", "v17b_n", "fell")
  adopt = h1[0] >= 0 and h1[1] > -0.05 and f1[0] <= 0 and proto.get("v17b_h") and proto.get("v17b_n")
  L += ["## H1 (primary): v17b_h - v17b_n", "",
        f"- both kept {fmt(h1)} (p={h1[3]:.4f}); both strict {fmt(d_both('v17b_h', 'v17b_n', 'strict'))}; "
        f"kept {fmt(d_req('v17b_h', 'v17b_n'))}; fell {fmt(f1)}; other moved {fmt(d_req('v17b_h', 'v17b_n', 'moved'))}",
        f"- verdict: **{'ADOPT hold' if adopt else 'DO NOT ADOPT'}** (point >= 0: {h1[0] >= 0}; lower > -5 pp: "
        f"{h1[1] > -0.05}; falls point <= 0: {f1[0] <= 0}; protocol: {bool(proto.get('v17b_h') and proto.get('v17b_n'))})", ""]
  h2 = d_both("v19c_h", "v19c_n")
  L += ["## H2 (secondary): v19c_h - v19c_n", "",
        f"- both kept {fmt(h2)} (p={h2[3]:.4f}); both strict {fmt(d_both('v19c_h', 'v19c_n', 'strict'))}; "
        f"kept {fmt(d_req('v19c_h', 'v19c_n'))}; fell {fmt(d_req('v19c_h', 'v19c_n', 'fell'))}", ""]
  h3 = d_both("v19c_h", "v17b_h")
  g = {"both strict lower > -5 pp": d_both("v19c_h", "v17b_h", "strict")[1] > -0.05,
       "fell diff <= +2 pp": d_req("v19c_h", "v17b_h", "fell")[0] <= 0.02,
       "pre-handoff >1 cm diff <= +2 pp": d_req("v19c_h", "v17b_h", "pre1")[0] <= 0.02,
       "protocol": bool(proto.get("v19c_h") and proto.get("v17b_h"))}
  L += ["## H3 (decision-relevant): v19c_h - v17b_h", "",
        f"- both kept {fmt(h3)} (p={h3[3]:.4f}); both strict {fmt(d_both('v19c_h', 'v17b_h', 'strict'))}; "
        f"kept {fmt(d_req('v19c_h', 'v17b_h'))}; fell {fmt(d_req('v19c_h', 'v17b_h', 'fell'))}; "
        f"pre-handoff >1 cm {fmt(d_req('v19c_h', 'v17b_h', 'pre1'))}",
        "- guards: " + "; ".join(f"{k}: {'ok' if v else 'VIOLATED'}" for k, v in g.items()),
        f"- V19c eligible again for the robustness checks: {h3[1] > 0 and all(g.values())}",
        f"- descriptive, without the hold: v19c_n - v17b_n both kept {fmt(d_both('v19c_n', 'v17b_n'))}", ""]
  L += ["## Paired layouts (both kept averaged over repeats)", "", "| comparison | first higher | equal | second higher |",
        "|---|---|---|---|"]
  for a, b in (("v17b_h", "v17b_n"), ("v19c_h", "v19c_n"), ("v19c_h", "v17b_h"), ("v19c_n", "v17b_n")):
    d = (both(a) - both(b)).reshape(-1)
    L.append(f"| {a} - {b} | {(d > 1e-9).sum()} | {(np.abs(d) <= 1e-9).sum()} | {(d < -1e-9).sum()} |")
  L.append("")
  (R / "report.md").write_text("\n".join(L) + "\n")
  print("\n".join(L))


if __name__ == "__main__":
  main()
