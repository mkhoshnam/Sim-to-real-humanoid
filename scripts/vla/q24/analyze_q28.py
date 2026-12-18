"""Step 28A analysis: the physical cost of looking (arm clearance) and matched controls that separate seeing from
reaching. Fresh seeds 10800-10807, timing q28, per-layout sizes, 3 repeats per arm.

Pre-registered in NOTES.md (anchor step28a). Unit: layout = instruction pair (env 2k, 2k+1) of one seed; 256 layouts.
Requests are averaged over the 3 repeats first; 95% CIs from a layout bootstrap (10,000 resamples, seed 0).
P1 (primary, mitigation): look_raise vs look. ADOPT raise if (a) pre-handoff disturbance (either object displaced
   > 1 cm before the expert first drives) is lower (CI upper bound < 0) AND (b) both-kept is non-inferior
   (CI lower bound > -5 pp). P1b: the same rule for always_raise vs always (supporting).
S1-S3 (decomposition, both-kept, Holm at 5% over three two-sided bootstrap p): always - keep (re-ranking after the
   turn), always - hold (turning vs a time-matched stationary recheck on every request), always_ret - always_stay
   (handing over turned vs returned, time-matched).
R (descriptive): look_raise_rec - look_raise, plus the first-view timeout rows.
Writes output/vla/q28/report.md.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[3] / "output/vla/q28"
SEEDS, REPS = tuple(range(10800, 10808)), (0, 1, 2)
ARMS = ("look", "always", "look_raise", "always_raise", "look_raise_rec", "keep", "hold", "always_ret", "always_stay")
B = 10000
DT = 0.02


def load(arm, seed, rep):
  return json.loads((R / f"{arm}_{seed}_r{rep}.json").read_text())


def metrics(j):
  ep, lg = j["episodes"], j["summary"]["look"]
  kept = np.array([e["success"] for e in ep], float)
  moved = np.array([e["other_moved"] for e in ep], float)
  pre = np.array([max(e["pre_handoff_disp"][:2]) for e in ep])
  obs_t = np.array([sum(l.get(k) or 0 for k in ("pose_steps", "turn_steps", "return_steps", "stay_steps", "restore_steps"))
                    for l in lg], float) * DT
  fd = np.array(j["summary"]["timing_audit"]["first_drive"], float)
  return dict(kept=kept, strict=kept * (1 - moved), clean=kept * (1 - moved) * (pre <= 0.03),
              wrong=np.array([e["first_lifted"] >= 0 and e["first_lifted"] != e["target"] for e in ep], float),
              fell=np.array([e["fell"] for e in ep], float), moved=moved,
              abst=np.array([l["final"] == "abstain" for l in lg], float),
              trig=np.array([l["trigger"] is not None for l in lg], float),
              pre1=(pre > 0.01).astype(float), pre3=(pre > 0.03).astype(float), prepeak=pre,
              obs_t=obs_t, handoff=np.where(fd >= 0, fd * DT, np.nan),
              tsucc=np.array([e["t_success"] if e["t_success"] is not None else np.nan for e in ep], float))


def boot(d, rng):
  n = len(d)
  m = d[rng.integers(0, n, (B, n))].mean(1)
  p = 2 * min((m <= 0).mean(), (m >= 0).mean())
  return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float(min(1.0, p))


def main():
  rng = np.random.default_rng(0)
  D, J, missing = {}, {}, []
  for arm in ARMS:
    for s in SEEDS:
      for r in REPS:
        try:
          J[(arm, s, r)] = load(arm, s, r)
          D[(arm, s, r)] = metrics(J[(arm, s, r)])
        except FileNotFoundError:
          missing.append(f"{arm}_{s}_r{r}")
  seeds = [s for s in SEEDS if all((a, s, r) in D for a in ARMS for r in REPS)]
  L = ["# Step 28A: the physical cost of looking and matched controls", "",
       f"Edge layout, fresh seeds {SEEDS[0]}-{SEEDS[-1]} (complete: {len(seeds)}), per-layout sizes, timing q28, 3 repeats "
       "per arm (GPU-balanced). Protocol: NOTES.md step28a.", ""]
  if missing:
    L += [f"MISSING runs ({len(missing)}): {missing[:10]}{' ...' if len(missing) > 10 else ''}", ""]

  # ---- protocol
  L += ["## Protocol checks", "", "| arm | runs | drive before 1st decision | releases w/o fresh estimate | turn/dwell ends | "
        "pose timeouts | reprojected frames (misses) | release/abstain reasons | check |", "|---|---|---|---|---|---|---|---|---|"]
  proto = {}
  for arm in ARMS:
    ks = [k for k in J if k[0] == arm]
    if not ks:
      continue
    au = [J[k]["summary"]["timing_audit"] for k in ks]
    pre = np.concatenate([a["drive_pre"] for a in au])
    rs = int(sum(sum(a["releases_stale"]) for a in au))
    logs = [lg for k in ks for lg in J[k]["summary"]["look"]]
    ends = Counter(lg.get("turn_end") for lg in logs if lg.get("turn_end"))
    reasons = Counter(e.get("reason") for lg in logs for e in lg["events"] if e["what"] in ("release", "abstain"))
    rf = sum(lg.get("reproj_frames", 0) for lg in logs)
    rm = sum(lg.get("reproj_miss", 0) for lg in logs)
    ok = bool((pre == 0).all()) and rs == 0 and set(ends) <= {"reached", "turn_timeout", "dwell_done", "return_timeout"}
    proto[arm] = ok
    L.append(f"| {arm} | {len(ks)} | {pre.sum():.0f} | {rs} | {dict(ends)} | {reasons.get('pose_timeout', 0)} | {rf} ({rm}) | "
             f"{dict(reasons)} | {'PASS' if ok else 'FAIL'} |")
  L.append("")

  def per_request(arm, key):
    v = [np.nanmean(np.stack([D[(arm, s, r)][key] for r in REPS]), 0) for s in seeds]
    return np.stack(v)  # [seed, 64]

  def both(arm, key="kept"):
    return np.stack([np.mean([D[(arm, s, r)][key].reshape(32, 2).min(1) for r in REPS], 0) for s in seeds])

  if not seeds:
    (R / "report.md").write_text("\n".join(L) + "\n"); print("\n".join(L)); return
  n_req = 64 * len(seeds)
  L += [f"## Outcomes (per request, mean over 3 repeats; {n_req} requests, {n_req // 2} layouts)", "",
        "| arm | both kept | both strict | both clean | kept | strict | wrong first lift | other moved | fell | abstained | "
        "pre-handoff >1 cm | >3 cm | peak (mm, mean) | observe time / request (s) | handoff (median s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
  for arm in ARMS:
    pr = lambda k: per_request(arm, k).mean()  # noqa: E731
    ho = np.concatenate([D[(arm, s, r)]["handoff"] for s in seeds for r in REPS])
    L.append(f"| {arm} | **{both(arm).mean():.1%}** | {both(arm, 'strict').mean():.1%} | {both(arm, 'clean').mean():.1%} | "
             f"{pr('kept'):.1%} | {pr('strict'):.1%} | {pr('wrong'):.1%} | {pr('moved'):.1%} | {pr('fell'):.1%} | "
             f"{pr('abst'):.1%} | {pr('pre1'):.1%} | {pr('pre3'):.1%} | {1000 * pr('prepeak'):.1f} | {pr('obs_t'):.2f} | "
             f"{np.nanmedian(ho):.2f} |")
  L.append("")

  def diff(a, b, key, layout_both=False):
    if layout_both:
      return boot((both(a, key) - both(b, key)).reshape(-1), rng)
    return boot((per_request(a, key) - per_request(b, key)).reshape(-1, 2).mean(1), rng)

  fmt = lambda x: f"{x[0]:+.1%} [{x[1]:+.1%}, {x[2]:+.1%}]"  # noqa: E731
  L += ["## P1: arm clearance (pre-registered adoption rule)", "",
        "| comparison | pre-handoff >1 cm | both kept | both strict | both clean | kept | observe time (s) | verdict |",
        "|---|---|---|---|---|---|---|---|"]
  for a, b, tag in (("look_raise", "look", "P1"), ("always_raise", "always", "P1b")):
    p1, bk = diff(a, b, "pre1"), diff(a, b, "kept", True)
    ot = (per_request(a, "obs_t") - per_request(b, "obs_t")).mean()
    ok = p1[2] < 0 and bk[1] > -0.05 and proto.get(a, False)
    L.append(f"| {tag}: {a} - {b} | {fmt(p1)} | {fmt(bk)} | {fmt(diff(a, b, 'strict', True))} | "
             f"{fmt(diff(a, b, 'clean', True))} | {fmt(diff(a, b, 'kept'))} | {ot:+.2f} | "
             f"{'ADOPT' if ok else 'NOT ADOPTED'} (disturbance upper {p1[2]:+.1%} < 0: {p1[2] < 0}; both-kept lower "
             f"{bk[1]:+.1%} > -5 pp: {bk[1] > -0.05}) |")
  L.append("")
  L += ["## S1-S3: decomposition (both kept, Holm over three)", "",
        "| test | comparison | both kept | both strict | kept | wrong first lift | pre-handoff >1 cm | verdict |",
        "|---|---|---|---|---|---|---|---|"]
  S = [("S1", "always", "keep"), ("S2", "always", "hold"), ("S3", "always_ret", "always_stay")]
  res = {h: diff(a, b, "kept", True) for h, a, b in S}
  order = sorted(res, key=lambda h: res[h][3])
  verdict, blocked = {}, False
  for k, h in enumerate(order):
    thr = 0.05 / (len(order) - k)
    rej = not blocked and res[h][3] < thr
    blocked = blocked or not rej
    verdict[h] = f"{('first better' if res[h][0] > 0 else 'second better') if rej else 'no claim'} (p={res[h][3]:.4f}, Holm {thr:.4f})"
  for h, a, b in S:
    L.append(f"| {h} | {a} - {b} | {fmt(res[h])} | {fmt(diff(a, b, 'strict', True))} | {fmt(diff(a, b, 'kept'))} | "
             f"{fmt(diff(a, b, 'wrong'))} | {fmt(diff(a, b, 'pre1'))} | {verdict[h]} |")
  L.append("")
  L += ["## Other differences (descriptive)", "", "| comparison | both kept | both clean | kept | pre-handoff >1 cm |",
        "|---|---|---|---|---|"]
  for a, b in (("look_raise_rec", "look_raise"), ("always", "look"), ("always_raise", "look_raise"), ("keep", "hold"),
               ("always_ret", "always"), ("always_stay", "always")):
    L.append(f"| {a} - {b} | {fmt(diff(a, b, 'kept', True))} | {fmt(diff(a, b, 'clean', True))} | {fmt(diff(a, b, 'kept'))} | "
             f"{fmt(diff(a, b, 'pre1'))} |")
  L.append("")
  # recovery rows: first-view timeouts in look_raise
  rows = [(s, r, i) for s in seeds for r in REPS for i, lg in enumerate(J[("look_raise", s, r)]["summary"]["look"])
          if any(e.get("reason") == "timeout_no_estimate" for e in lg["events"])]
  if rows:
    kr = sum(D[("look_raise_rec", s, r)]["kept"][i] for s, r, i in rows)
    ka = sum(D[("always_raise", s, r)]["kept"][i] for s, r, i in rows)
    rec = Counter(e["what"] for s, r, i in rows for e in J[("look_raise_rec", s, r)]["summary"]["look"][i]["events"]
                  if e["what"].startswith("recover"))
    L.append(f"- first-view timeout rows in look_raise (n={len(rows)}): kept look_raise_rec {int(kr)}, always_raise {int(ka)}, "
             f"look_raise 0 by construction; recovery events in look_raise_rec on those rows {dict(rec)}")
  # keep: association
  kl = [lg for s in seeds for r in REPS for lg in J[("keep", s, r)]["summary"]["look"]]
  lost = sum(1 for lg in kl for e in lg["events"] if e.get("reason") == "lost track after turn")
  turned = sum(1 for lg in kl if lg.get("turn_end") == "reached")
  L.append(f"- keep: {turned} turns with a kept track; lost after the turn {lost}; reprojected frames "
           f"{sum(lg.get('reproj_frames', 0) for lg in kl)}, misses {sum(lg.get('reproj_miss', 0) for lg in kl)}")
  rl = [lg for s in seeds for r in REPS for lg in J[("always_ret", s, r)]["summary"]["look"]]
  L.append(f"- always_ret: returns completed {sum(1 for lg in rl if lg.get('return_steps') is not None)}; lost after return "
           f"{sum(1 for lg in rl for e in lg['events'] if e.get('reason') == 'no fresh estimate after second view')}")
  L.append("")
  # ---- exploratory (added after the run, not pre-registered): split by the first view
  tr = per_request("look", "trig") >= 0.5  # [seed, 64]: look arm's first view had no defensible target (majority of reps)
  lt = tr.reshape(len(seeds), 32, 2).any(2)  # layout with at least one triggered request
  L += ["## Exploratory split by the first view (added after the run; not pre-registered)", "",
        f"Triggered = the look arm found no defensible first-view target in at least 2 of 3 repeats "
        f"({tr.mean():.1%} of requests; {lt.mean():.1%} of layouts contain one).", "",
        "| comparison | kept, triggered requests | kept, untriggered requests | both kept, layouts with a trigger | "
        "both kept, layouts without |", "|---|---|---|---|---|"]
  for a, b in (("always", "keep"), ("always", "hold"), ("always_ret", "always_stay"), ("always", "look"),
               ("look_raise", "look"), ("always_raise", "always"), ("keep", "hold")):
    dk = per_request(a, "kept") - per_request(b, "kept")
    db = both(a) - both(b)
    L.append(f"| {a} - {b} | {fmt(boot(dk[tr], rng))} | {fmt(boot(dk[~tr], rng))} | {fmt(boot(db[lt], rng))} | "
             f"{fmt(boot(db[~lt], rng))} |")
  L.append("")
  L += ["| arm | kept, triggered | kept, untriggered | abstained, triggered | abstained, untriggered |", "|---|---|---|---|---|"]
  for arm in ARMS:
    k, ab = per_request(arm, "kept"), per_request(arm, "abst")
    L.append(f"| {arm} | {k[tr].mean():.1%} | {k[~tr].mean():.1%} | {ab[tr].mean():.1%} | {ab[~tr].mean():.1%} |")
  L.append("")
  (R / "report.md").write_text("\n".join(L) + "\n")
  print("\n".join(L))


if __name__ == "__main__":
  main()
