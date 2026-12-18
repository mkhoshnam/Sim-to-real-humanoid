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

R = Path(__file__).resolve().parents[3] / "output/vla/q28a2"
SEEDS, REPS = tuple(range(10900, 10908)), (0, 1, 2)
ARMS = ("look_raise", "look_raise_abs", "hold", "hold_rank", "always", "always_rank", "none")
B = 10000
DT = 0.02


def load(arm, seed, rep):
  return json.loads((R / f"{arm}_{seed}_r{rep}.json").read_text())


def metrics(j):
  ep, lg = j["episodes"], j["summary"]["look"]
  kept = np.array([e["success"] for e in ep], float)
  moved = np.array([e["other_moved"] for e in ep], float)
  # runs started after a logging bug (scene_look.py edit ~13:30 Dec 16; NOTES step28a2-results) lack the displacement
  # fields: NaN, so disturbance / clean metrics come from the runs that recorded them
  pre = np.array([max(e["pre_handoff_disp"][:2]) if "pre_handoff_disp" in e else np.nan for e in ep])
  obs_t = np.array([sum(l.get(k) or 0 for k in ("pose_steps", "turn_steps", "return_steps", "stay_steps", "restore_steps"))
                    for l in lg], float) * DT
  fd = np.array(j["summary"]["timing_audit"]["first_drive"], float)
  nanp = np.isnan(pre)
  return dict(kept=kept, strict=kept * (1 - moved), clean=np.where(nanp, np.nan, kept * (1 - moved) * (pre <= 0.03)),
              wrong=np.array([e["first_lifted"] >= 0 and e["first_lifted"] != e["target"] for e in ep], float),
              fell=np.array([e["fell"] for e in ep], float), moved=moved,
              abst=np.array([l["final"] == "abstain" for l in lg], float),
              trig=np.array([l["trigger"] is not None for l in lg], float),
              pre1=np.where(nanp, np.nan, pre > 0.01), pre3=np.where(nanp, np.nan, pre > 0.03), prepeak=pre,
              obs_t=obs_t, handoff=np.where(fd >= 0, fd * DT, np.nan),
              tsucc=np.array([e["t_success"] if e["t_success"] is not None else np.nan for e in ep], float))


def boot(d, rng):
  d = np.asarray(d, float)
  d = d[~np.isnan(d)]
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
  L = ["# Step 28A2: corrected controls (confidence rule, q28 always-act baseline)", "",
       f"Edge layout, fresh seeds {SEEDS[0]}-{SEEDS[-1]} (complete: {len(seeds)}), timing q28, 3 repeats per arm. "
       "Protocol: NOTES.md step28a2.", ""]
  nmiss = sum(1 for k in D if np.isnan(D[k]["pre1"]).all())
  L += [f"Displacement fields missing in {nmiss} of {len(D)} runs (logging bug); disturbance and clean metrics use the "
        "remaining runs (nan-aware means; layouts with no recorded repeat are dropped from those comparisons).", ""]
  if missing:
    L += [f"MISSING runs ({len(missing)}): {missing[:10]}{' ...' if len(missing) > 10 else ''}", ""]
  L += ["## Protocol checks", "", "| arm | runs | drive before 1st decision | releases w/o fresh estimate | turn/dwell ends | "
        "release/abstain reasons | rule | check |", "|---|---|---|---|---|---|---|---|"]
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
    rules = Counter(J[k]["summary"].get("rule") for k in ks)
    ok = bool((pre == 0).all()) and rs == 0 and set(ends) <= {"reached", "turn_timeout", "dwell_done"}
    proto[arm] = ok
    L.append(f"| {arm} | {len(ks)} | {pre.sum():.0f} | {rs} | {dict(ends)} | {dict(reasons)} | {dict(rules)} | "
             f"{'PASS' if ok else 'FAIL'} |")
  L.append("")
  if not seeds:
    (R / "report.md").write_text("\n".join(L) + "\n"); print("\n".join(L)); return

  def per_request(arm, key):
    return np.stack([np.nanmean(np.stack([D[(arm, s, r)][key] for r in REPS]), 0) for s in seeds])

  def both(arm, key="kept"):
    return np.stack([np.nanmean([D[(arm, s, r)][key].reshape(32, 2).min(1) for r in REPS], 0) for s in seeds])

  tr = per_request("look_raise", "trig") >= 0.5   # triggered request (pre-registered definition, as Step 28A)
  lt = tr.reshape(len(seeds), 32, 2).any(2)
  n_req = 64 * len(seeds)
  L += [f"## Outcomes ({n_req} requests, {n_req // 2} layouts; triggered = look_raise found no defensible first-view "
        f"target in >= 2 of 3 repeats: {tr.mean():.1%} of requests)", "",
        "| arm | both kept | both strict | both clean | kept | kept, triggered | kept, untriggered | abstained | "
        "abstained, untriggered | wrong first lift | other moved | fell | pre-handoff >1 cm | >3 cm | observe s | handoff s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
  for arm in ARMS:
    pr = lambda k: np.nanmean(per_request(arm, k))  # noqa: E731
    k_, ab = per_request(arm, "kept"), per_request(arm, "abst")
    ho = np.concatenate([D[(arm, s, r)]["handoff"] for s in seeds for r in REPS])
    L.append(f"| {arm} | **{both(arm).mean():.1%}** | {both(arm, 'strict').mean():.1%} | {np.nanmean(both(arm, 'clean')):.1%} | "
             f"{pr('kept'):.1%} | {k_[tr].mean():.1%} | {k_[~tr].mean():.1%} | {pr('abst'):.1%} | {ab[~tr].mean():.1%} | "
             f"{pr('wrong'):.1%} | {pr('moved'):.1%} | {pr('fell'):.1%} | {pr('pre1'):.1%} | {pr('pre3'):.1%} | "
             f"{pr('obs_t'):.2f} | {np.nanmedian(ho):.2f} |")
  L.append("")
  fmt = lambda x: f"{x[0]:+.1%} [{x[1]:+.1%}, {x[2]:+.1%}]"  # noqa: E731

  def d_both(a, b, key="kept", mask=None):
    d = both(a, key) - both(b, key)
    return boot(d[mask] if mask is not None else d.reshape(-1), rng)

  def d_req(a, b, key="kept", mask=None):
    d = per_request(a, key) - per_request(b, key)
    return boot(d[mask], rng) if mask is not None else boot(d.reshape(-1, 2).mean(1), rng)

  # V1 (primary): viewpoint under the same (rank) rule; B1: replication of conditional look vs always-act. Holm.
  H = {"V1": ("always_rank", "hold_rank"), "B1": ("look_raise", "none")}
  res = {h: d_both(a, b) for h, (a, b) in H.items()}
  order = sorted(res, key=lambda h: res[h][3])
  verdict, blocked = {}, False
  for k, h in enumerate(order):
    thr = 0.05 / (len(order) - k)
    rej = not blocked and res[h][3] < thr
    blocked = blocked or not rej
    verdict[h] = f"{('first better' if res[h][0] > 0 else 'second better') if rej else 'no claim'} (p={res[h][3]:.4f}, Holm {thr:.4f})"
  L += ["## V1 / B1 (both kept, Holm over two)", "", "| test | comparison | both kept | both strict | kept | kept, triggered | "
        "kept, untriggered | both kept, layouts without a trigger | verdict |", "|---|---|---|---|---|---|---|---|---|"]
  for h, (a, b) in H.items():
    L.append(f"| {h} | {a} - {b} | {fmt(res[h])} | {fmt(d_both(a, b, 'strict'))} | {fmt(d_req(a, b))} | "
             f"{fmt(d_req(a, b, mask=tr))} | {fmt(d_req(a, b, mask=~tr))} | {fmt(d_both(a, b, mask=~lt))} | {verdict[h]} |")
  L.append("")
  # C1: consistent absolute rule
  c1 = d_both("look_raise_abs", "look_raise")
  adopt = c1[0] >= 0 and c1[1] > -0.05 and proto.get("look_raise_abs", False)
  L += ["## C1: consistent absolute confidence rule (pre-registered adoption rule)", "",
        f"- look_raise_abs - look_raise both kept {fmt(c1)}; both clean {fmt(d_both('look_raise_abs', 'look_raise', 'clean'))}; "
        f"kept {fmt(d_req('look_raise_abs', 'look_raise'))}; wrong first lift {fmt(d_req('look_raise_abs', 'look_raise', 'wrong'))}; "
        f"abstained {fmt(d_req('look_raise_abs', 'look_raise', 'abst'))}; triggered "
        f"{per_request('look_raise_abs', 'trig').mean():.1%} vs {per_request('look_raise', 'trig').mean():.1%}",
        f"- verdict: {'ADOPT abs' if adopt else 'KEEP legacy'} (point >= 0: {c1[0] >= 0}; lower {c1[1]:+.1%} > -5 pp: {c1[1] > -0.05})", ""]
  L += ["## Descriptive", "", "| comparison | both kept | kept, triggered | kept, untriggered | abstained, untriggered |",
        "|---|---|---|---|---|"]
  for a, b in (("always", "hold"), ("always_rank", "always"), ("hold_rank", "hold"), ("look_raise", "always"),
               ("always", "none"), ("hold_rank", "none")):
    L.append(f"| {a} - {b} | {fmt(d_both(a, b))} | {fmt(d_req(a, b, mask=tr))} | {fmt(d_req(a, b, mask=~tr))} | "
             f"{fmt(d_req(a, b, 'abst', mask=~tr))} |")
  L.append("")
  # E: image-edge truncation of the candidates (candidate boxes from --cand_meta)
  L += ["## Image-edge contact of the chosen candidate (rows: final decision of the view)", "",
        "| arm | view | decision | n | chosen touches the edge | other touches the edge |",
        "|---|---|---|---|---|---|"]
  for arm in ("hold", "always", "hold_rank", "always_rank", "look_raise"):
    rows = Counter()
    for s in seeds:
      for r in REPS:
        j = J[(arm, s, r)]
        for i, lg in enumerate(j["summary"]["look"]):
          for view in ("first", "second"):
            v = lg.get(view)
            if not isinstance(v, dict) or "cands" not in v or not v["cands"]:
              continue
            if view == "second":
              dec = "abstain" if lg["final"] == "abstain" else "accepted"
            else:
              dec = "trigger" if lg["trigger"] not in (None, "always", "hold") else "accepted"
            c = v["cands"]
            ch = c[v["index"]] if v["index"] < len(c) else c[0]
            ot = [c[k] for k in range(len(c)) if k != v["index"]]
            key = (view, dec)
            rows[key + ("n",)] += 1
            rows[key + ("ce",)] += ch["edge"]
            rows[key + ("oe",)] += bool(ot and ot[0]["edge"])
    for view in ("first", "second"):
      for dec in ("accepted", "trigger", "abstain"):
        n = rows[(view, dec, "n")]
        if n:
          L.append(f"| {arm} | {view} | {dec} | {n} | {rows[(view, dec, 'ce')] / n:.1%} | {rows[(view, dec, 'oe')] / n:.1%} |")
  L.append("")
  (R / "report.md").write_text("\n".join(L) + "\n")
  print("\n".join(L))


if __name__ == "__main__":
  main()
