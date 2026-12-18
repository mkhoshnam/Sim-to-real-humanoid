"""Step 26b analysis: legacy vs timing-corrected controller (none / look), 3 repeats per arm, edge layout.

Pre-registered in NOTES.md (anchor step26b). Unit: layout = instruction pair (env 2k, 2k+1) of one seed; 128 layouts.
Requests are averaged over the 3 repeats first. 95% CIs from a layout bootstrap (10,000 resamples, seed 0).
Writes output/vla/q26b/report.md.
"""
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[3] / "output/vla/q26b"
SEEDS, REPS = (10400, 10401, 10402, 10403), (0, 1, 2)
ARMS = ("none_legacy", "none_fixed", "look_legacy", "look_fixed")
B = 10000


def load(arm, seed, rep):
  return json.loads((R / f"{arm}_{seed}_r{rep}.json").read_text())


def metrics(j):
  ep = j["episodes"]
  wrong = [e["first_lifted"] >= 0 and e["first_lifted"] != e["target"] for e in ep]
  return dict(kept=np.array([e["success"] for e in ep], float), wrong=np.array(wrong, float),
              fell=np.array([e["fell"] for e in ep], float), moved=np.array([e["other_moved"] for e in ep], float),
              placed=np.array([e["placed_ever"] for e in ep], float),
              tsucc=np.array([e["t_success"] if e["t_success"] is not None else np.nan for e in ep], float))


def boot(diff_layout, rng):
  n = len(diff_layout)
  idx = rng.integers(0, n, (B, n))
  m = diff_layout[idx].mean(1)
  return float(diff_layout.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def binom_two_sided(k, n):
  if n == 0:
    return 1.0
  k = min(k, n - k)
  return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
  rng = np.random.default_rng(0)
  D, J = {}, {}
  missing = []
  for arm in ARMS:
    for s in SEEDS:
      for r in REPS:
        try:
          j = load(arm, s, r)
        except FileNotFoundError:
          missing.append(f"{arm}_{s}_r{r}")
          continue
        J[(arm, s, r)] = j
        D[(arm, s, r)] = metrics(j)
  L = ["# Step 26b: timing corrections, matched comparison", "",
       "Edge layout, seeds 10400-10403, 3 repeats per arm (GPU-balanced). Protocol: NOTES.md step26b.", ""]
  if missing:
    L += [f"MISSING runs: {missing}", ""]
  # ---- protocol / timing audit
  L += ["## Timing audit (robot-side bookkeeping)", "",
        "| arm | runs | drive steps before 1st decision (mean/env) | envs with any | drive steps w/o estimate since lock (mean/env) "
        "| releases w/o fresh estimate / releases | first expert step (median) |", "|---|---|---|---|---|---|---|"]
  proto = {}
  for arm in ARMS:
    ks = [k for k in J if k[0] == arm]
    if not ks:
      continue
    pre = np.concatenate([J[k]["summary"]["timing_audit"]["drive_pre"] for k in ks])
    stale = np.concatenate([J[k]["summary"]["timing_audit"]["drive_stale"] for k in ks])
    rs = sum(J[k]["summary"]["timing_audit"]["releases_stale"][i] for k in ks for i in range(64))
    rl = sum(J[k]["summary"]["timing_audit"]["releases"][i] for k in ks for i in range(64))
    fd = np.concatenate([J[k]["summary"]["timing_audit"]["first_drive"] for k in ks])
    L.append(f"| {arm} | {len(ks)} | {pre.mean():.2f} | {(pre > 0).sum()} | {stale.mean():.2f} | {int(rs)}/{int(rl)} | "
             f"{np.median(fd[fd >= 0]):.0f} |")
    if arm.endswith("fixed"):
      logged = sum(sum(1 for e in lg["events"] if e.get("reason") == "released_stale")
                   for k in ks for lg in J[k]["summary"]["look"])
      turn_ends = Counter(lg.get("turn_end") for k in ks for lg in J[k]["summary"]["look"] if lg["trigger"])
      reasons = Counter(e.get("reason") for k in ks for lg in J[k]["summary"]["look"] for e in lg["events"]
                        if e["what"] in ("release", "abstain"))
      lat = Counter(lg["first"]["delivered_step"] - lg["first"]["capture_step"] for k in ks
                    for lg in J[k]["summary"]["look"] if isinstance(lg["first"], dict))
      ok = (pre == 0).all() and int(rs) <= logged and set(turn_ends) <= {"reached", "turn_timeout"}
      proto[arm] = ok
      L.append(f"|  | protocol check: {'PASS' if ok else 'FAIL'} (pre-decision drive 0: {(pre == 0).all()}; stale releases "
               f"{int(rs)} vs logged timeouts {logged}; turn ends {dict(turn_ends)}) | release/abstain reasons {dict(reasons)} | "
               f"capture->decision steps {dict(sorted(lat.items()))} | | | |")
  L.append("")
  # ---- outcomes
  def per_request(arm, key):
    """[seed, env] mean over repeats; None if any repeat missing."""
    out = []
    for s in SEEDS:
      v = [D[(arm, s, r)][key] for r in REPS if (arm, s, r) in D]
      if len(v) != len(REPS):
        return None
      out.append(np.nanmean(np.stack(v), 0) if key == "tsucc" else np.mean(v, 0))
    return np.stack(out)

  def both_kept(arm):
    out = []
    for s in SEEDS:
      v = [D[(arm, s, r)]["kept"].reshape(32, 2).min(1) for r in REPS if (arm, s, r) in D]
      if len(v) != len(REPS):
        return None
      out.append(np.mean(v, 0))
    return np.stack(out)  # [seed, 32]

  L += ["## Outcomes (rates per request, mean over 3 repeats; 256 requests, 128 layouts)", "",
        "| arm | kept per run | kept | both kept (layout) | wrong first lift | fell | other moved | time to success (median s) |",
        "|---|---|---|---|---|---|---|---|"]
  for arm in ARMS:
    k = per_request(arm, "kept")
    if k is None:
      continue
    runs = [int(D[(arm, s, r)]["kept"].sum()) for r in REPS for s in SEEDS]
    per_run = [sum(int(D[(arm, s, r)]["kept"].sum()) for s in SEEDS) for r in REPS]
    ts = np.concatenate([D[(arm, s, r)]["tsucc"] for s in SEEDS for r in REPS])
    L.append(f"| {arm} | {per_run} of 256 | {k.mean():.1%} | {both_kept(arm).mean():.1%} | "
             f"{per_request(arm, 'wrong').mean():.1%} | {per_request(arm, 'fell').mean():.1%} | "
             f"{per_request(arm, 'moved').mean():.1%} | {np.nanmedian(ts):.2f} |")
  L.append("")
  L += ["## Differences (95% layout bootstrap CI)", "", "| comparison | kept | both kept | wrong first lift | adoption rule |",
        "|---|---|---|---|---|"]
  for a, b, rule in (("none_fixed", "none_legacy", True), ("look_fixed", "look_legacy", True),
                     ("look_legacy", "none_legacy", False), ("look_fixed", "none_fixed", False)):
    ka, kb = per_request(a, "kept"), per_request(b, "kept")
    if ka is None or kb is None:
      continue
    dk = (ka - kb).reshape(-1, 2).mean(1)  # per layout (mean of its 2 requests)
    db = (both_kept(a) - both_kept(b)).reshape(-1)
    dw = (per_request(a, "wrong") - per_request(b, "wrong")).reshape(-1, 2).mean(1)
    m, lo, hi = boot(dk, rng)
    mb, lob, hib = boot(db, rng)
    mw, low, hiw = boot(dw, rng)
    verdict = ""
    if rule:
      passed = proto.get(a, False) and lo > -0.05
      verdict = f"{'ADOPT' if passed else 'NOT ADOPTED'} (protocol {'pass' if proto.get(a) else 'fail'}, lower bound {lo:+.1%} vs -5 pp)"
    L.append(f"| {a} - {b} | {m:+.1%} [{lo:+.1%}, {hi:+.1%}] | {mb:+.1%} [{lob:+.1%}, {hib:+.1%}] | "
             f"{mw:+.1%} [{low:+.1%}, {hiw:+.1%}] | {verdict} |")
  L.append("")
  # ---- look details
  L += ["## Look mode details", ""]
  for arm in ("look_legacy", "look_fixed"):
    ks = [k for k in J if k[0] == arm]
    if not ks:
      continue
    trig = [(k, i) for k in ks for i, lg in enumerate(J[k]["summary"]["look"]) if lg["trigger"]]
    kept_t = sum(D[k]["kept"][i] for k, i in trig)
    fin = Counter(J[k]["summary"]["look"][i]["final"] for k, i in trig)
    L.append(f"- {arm}: triggered {len(trig)}/{64 * len(ks)} request-runs; kept {int(kept_t)}; final phases {dict(fin)}.")
  # untriggered requests: never triggered in any look_legacy run
  if all((("look_legacy", s, r) in J) for s in SEEDS for r in REPS) and per_request("none_legacy", "kept") is not None:
    never = np.stack([np.stack([[lg["trigger"] is None for lg in J[("look_legacy", s, r)]["summary"]["look"]] for r in REPS]).all(0)
                      for s in SEEDS])  # [seed, env]
    kl, kn = per_request("look_legacy", "kept"), per_request("none_legacy", "kept")
    d = (kl - kn)[never]
    w, l_ = int((d > 0).sum()), int((d < 0).sum())
    lay_ok = never.reshape(4, 32, 2).all(2).reshape(-1)
    dl = (kl - kn).reshape(-1, 2).mean(1)[lay_ok]
    m, lo, hi = boot(dl, rng)
    L.append(f"- Open Step 25 question (requests never triggered in any look-legacy run, n={int(never.sum())}): kept "
             f"look-legacy {kl[never].mean():.1%} vs none-legacy {kn[never].mean():.1%}; requests better/worse {w}/{l_} "
             f"(sign test p={binom_two_sided(w, w + l_):.3g}); fully untriggered layouts {int(lay_ok.sum())}: difference "
             f"{m:+.1%} [{lo:+.1%}, {hi:+.1%}].")
  L.append("")
  (R / "report.md").write_text("\n".join(L) + "\n")
  print("\n".join(L))


if __name__ == "__main__":
  main()
