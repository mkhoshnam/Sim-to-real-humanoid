"""Step 27 analysis: confirmation of conditional look-again against always-act and three controls (abstain, always
look, wait without turning), timing q27, fresh seeds 10700-10707, per-layout object sizes, 3 repeats per arm.

Pre-registered in NOTES.md (anchor step27). Unit: layout = instruction pair (env 2k, 2k+1) of one seed; 256 layouts.
Requests are averaged over the 3 repeats first. 95% CIs from a layout bootstrap (10,000 resamples, seed 0).
Primary (H1): both-kept, look - none, CI lower bound > 0. Secondary (Holm over H2-H4 at 5%, two-sided bootstrap p):
look - wait, look - always, look - abstain on both-kept.
Writes output/vla/q27/report.md.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from look import LOOK_YAW, YAW_TOL  # noqa: E402

R = Path(__file__).resolve().parents[3] / "output/vla/q27"
SEEDS, REPS = tuple(range(10700, 10708)), (0, 1, 2)
ARMS = ("none", "abstain", "always", "wait", "look", "look_rel")
B = 10000
DT = 0.02
SIZE_OF_H = {0.058: "54x58", 0.070: "46x70", 0.046: "64x46", 0.052: "58x52"}


def load(arm, seed, rep):
  return json.loads((R / f"{arm}_{seed}_r{rep}.json").read_text())


def metrics(j):
  ep = j["episodes"]
  wrong = [e["first_lifted"] >= 0 and e["first_lifted"] != e["target"] for e in ep]
  kept = np.array([e["success"] for e in ep], float)
  moved = np.array([e["other_moved"] for e in ep], float)
  fin = [lg["final"] for lg in j["summary"]["look"]]
  return dict(kept=kept, strict=kept * (1 - moved), wrong=np.array(wrong, float),
              fell=np.array([e["fell"] for e in ep], float), moved=moved,
              abst=np.array([f == "abstain" for f in fin], float),
              trig=np.array([lg["trigger"] is not None for lg in j["summary"]["look"]], float),
              tsucc=np.array([e["t_success"] if e["t_success"] is not None else np.nan for e in ep], float),
              size=[SIZE_OF_H.get(round(e["objects"][0]["dims"][-1], 3), "?") for e in ep])


def boot(d, rng):
  n = len(d)
  m = d[rng.integers(0, n, (B, n))].mean(1)
  p = 2 * min((m <= 0).mean(), (m >= 0).mean())
  return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float(min(1.0, p))


def settle_check(J, arm):
  """Offline: encoder velocity without per-step noise (sim, scoring only) around each settle event."""
  vs, ys = [], []
  for (a, s, r), j in J.items():
    if a != arm:
      continue
    f = R / f"{arm}_{s}_r{r}_trace.npz"
    if not f.exists():
      continue
    q = np.load(f)["q"][:, :, 0]
    for i, lg in enumerate(j["summary"]["look"]):
      ev = [e["step"] for e in lg["events"] if e["what"] == "settled"]
      if not ev:
        continue
      t = ev[0]
      v = np.abs(np.diff(q[max(t - 1, 0):t + 5, i])) / DT
      vs.append(v.max())
      ys.append(abs(q[t, i] - LOOK_YAW))
  return np.array(vs), np.array(ys)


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
  L = ["# Step 27: confirmation of look-again on fresh scenes", "",
       f"Edge layout, fresh seeds {SEEDS[0]}-{SEEDS[-1]}, per-layout sizes (--size_rng), timing q27, 3 repeats per arm "
       "(GPU-balanced). Protocol: NOTES.md step27.", ""]
  if missing:
    L += [f"MISSING runs ({len(missing)}): {missing[:12]}{' ...' if len(missing) > 12 else ''}", ""]
  # ---- protocol
  L += ["## Protocol checks (robot-side bookkeeping)", "",
        "| arm | runs | drive before 1st decision | releases w/o fresh estimate / releases | logged released_stale | "
        "turn ends | turn steps (median) | release/abstain reasons | check |", "|---|---|---|---|---|---|---|---|---|"]
  proto = {}
  for arm in ARMS:
    ks = [k for k in J if k[0] == arm]
    if not ks:
      continue
    au = [J[k]["summary"]["timing_audit"] for k in ks]
    pre = np.concatenate([a["drive_pre"] for a in au])
    rs, rl = int(sum(sum(a["releases_stale"]) for a in au)), int(sum(sum(a["releases"]) for a in au))
    logs = [lg for k in ks for lg in J[k]["summary"]["look"]]
    logged = sum(1 for lg in logs for e in lg["events"] if e.get("reason") == "released_stale")
    ends = Counter(lg.get("turn_end") for lg in logs if lg["trigger"])
    tsteps = [lg["turn_steps"] for lg in logs if lg.get("turn_steps") is not None]
    reasons = Counter(e.get("reason") for lg in logs for e in lg["events"] if e["what"] in ("release", "abstain"))
    ok = bool((pre == 0).all()) and rs <= logged and (arm == "look_rel" or logged == 0) and \
        set(ends) <= {"reached", "turn_timeout", "dwell_done", None}
    proto[arm] = ok
    L.append(f"| {arm} | {len(ks)} | {pre.sum():.0f} | {rs}/{rl} | {logged} | {dict(ends)} | "
             f"{np.median(tsteps) if tsteps else '-'} | {dict(reasons)} | {'PASS' if ok else 'FAIL'} |")
  L.append("")
  L += ["Settle quality (offline, encoder without per-step noise; max |velocity| from 1 step before to 4 after the "
        "settle decision):", ""]
  for arm in ("always", "look", "look_rel"):
    v, y = settle_check(J, arm)
    if len(v):
      L.append(f"- {arm}: {len(v)} settles; |v| median {np.median(v):.3f}, p95 {np.percentile(v, 95):.3f}, max "
               f"{v.max():.3f} rad/s; > 0.1 rad/s: {(v > 0.1).mean():.1%}; |yaw - target| > tol: {(y > YAW_TOL).mean():.1%}")
  L.append("")

  # ---- outcomes
  def per_request(arm, key):
    out = []
    for s in SEEDS:
      v = [D[(arm, s, r)][key] for r in REPS if (arm, s, r) in D]
      if len(v) != len(REPS):
        return None
      out.append(np.nanmean(np.stack(v), 0) if key == "tsucc" else np.mean(v, 0))
    return np.stack(out)  # [seed, 64]

  def both(arm):
    out = []
    for s in SEEDS:
      v = [D[(arm, s, r)]["kept"].reshape(32, 2).min(1) for r in REPS if (arm, s, r) in D]
      if len(v) != len(REPS):
        return None
      out.append(np.mean(v, 0))
    return np.stack(out)  # [seed, 32]

  n_req = 64 * len(SEEDS)
  L += [f"## Outcomes (per request, mean over 3 repeats; {n_req} requests, {n_req // 2} layouts)", "",
        "| arm | kept per repeat | both kept | kept | strict | wrong first lift | other moved | fell | abstained | "
        "triggered | time to success (median s) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
  for arm in ARMS:
    k = per_request(arm, "kept")
    if k is None:
      continue
    per_rep = [sum(int(D[(arm, s, r)]["kept"].sum()) for s in SEEDS) for r in REPS]
    ts = np.concatenate([D[(arm, s, r)]["tsucc"] for s in SEEDS for r in REPS])
    L.append(f"| {arm} | {per_rep} of {n_req} | **{both(arm).mean():.1%}** | {k.mean():.1%} | "
             f"{per_request(arm, 'strict').mean():.1%} | {per_request(arm, 'wrong').mean():.1%} | "
             f"{per_request(arm, 'moved').mean():.1%} | {per_request(arm, 'fell').mean():.1%} | "
             f"{per_request(arm, 'abst').mean():.1%} | {per_request(arm, 'trig').mean():.1%} | {np.nanmedian(ts):.2f} |")
  L.append("")
  L += ["## Pre-registered tests and other differences (95% layout bootstrap CI)", "",
        "| comparison | both kept | kept | strict | wrong first lift | other moved | verdict |",
        "|---|---|---|---|---|---|---|"]
  tests = [("look", "none", "H1"), ("look", "wait", "H2"), ("look", "always", "H3"), ("look", "abstain", "H4"),
           ("look_rel", "look", ""), ("always", "none", ""), ("wait", "none", ""), ("abstain", "none", "")]
  res = {}
  for a, b, h in tests:
    if both(a) is None or both(b) is None:
      continue
    row = [boot((both(a) - both(b)).reshape(-1), rng)]
    for key in ("kept", "strict", "wrong", "moved"):
      row.append(boot((per_request(a, key) - per_request(b, key)).reshape(-1, 2).mean(1), rng))
    res[(a, b, h)] = row
  by_h = {h: row for (a, b, h), row in res.items() if h}
  verdict = {}
  if "H1" in by_h:
    lo = by_h["H1"][0][1]
    verdict["H1"] = f"{'CONFIRMED' if lo > 0 and proto.get('look') else 'NOT CONFIRMED'} (lower bound {lo:+.1%}, " \
                    f"protocol {'pass' if proto.get('look') else 'fail'})"
  hs = sorted([h for h in ("H2", "H3", "H4") if h in by_h], key=lambda h: by_h[h][0][3])
  blocked = False
  for k, h in enumerate(hs):  # Holm step-down
    m, p = by_h[h][0][0], by_h[h][0][3]
    thr = 0.05 / (len(hs) - k)
    rej = not blocked and p < thr
    blocked = blocked or not rej
    verdict[h] = f"{('look better' if m > 0 else 'look worse') if rej else 'no claim'} (p={p:.4f}, Holm {thr:.4f})"
  for (a, b, h), row in res.items():
    cells = " | ".join(f"{m:+.1%} [{lo:+.1%}, {hi:+.1%}]" for m, lo, hi, _ in row)
    L.append(f"| {h + ': ' if h else ''}{a} - {b} | {cells} | {verdict.get(h, '')} |")
  L.append("")
  # ---- triggered requests and sizes
  L += ["## Where the difference comes from", ""]
  trig_k = [(s, r, i) for s in SEEDS for r in REPS if ("look", s, r) in D for i in range(64) if D[("look", s, r)]["trig"][i]]
  if trig_k and all(("none", s, r) in D for s, r, _ in trig_k):
    for key in ("kept", "strict", "wrong", "moved", "fell"):
      a = sum(D[("look", s, r)][key][i] for s, r, i in trig_k)
      b = sum(D[("none", s, r)][key][i] for s, r, i in trig_k)
      L.append(f"- triggered look request-runs (n={len(trig_k)}, same request and repeat index in none): {key} "
               f"look {int(a)} vs none {int(b)}")
    extra = sum(D[("look", s, r)]["kept"].sum() - D[("none", s, r)]["kept"].sum() for s in SEEDS for r in REPS)
    extra_t = sum(D[("look", s, r)]["kept"][i] - D[("none", s, r)]["kept"][i] for s, r, i in trig_k)
    L.append(f"- extra kept look - none: {int(extra)} in total, {int(extra_t)} on triggered request-runs")
  # added after the interim look (not pre-registered): requests never triggered in any look run behave identically
  # in look and none (same controller path), so any difference there is run-to-run noise
  if all(("look", s, r) in D and ("none", s, r) in D for s in SEEDS for r in REPS):
    never = np.stack([np.stack([1 - D[("look", s, r)]["trig"] for r in REPS]).min(0) for s in SEEDS]).astype(bool)
    kl, kn = per_request("look", "kept"), per_request("none", "kept")
    d = (kl - kn)[never]
    w_, l_ = int((d > 0).sum()), int((d < 0).sum())
    lay = never.reshape(len(SEEDS), 32, 2).all(2).reshape(-1)
    m, lo, hi, p = boot((kl - kn).reshape(-1, 2).mean(1)[lay], rng)
    L.append(f"- never-triggered requests (n={int(never.sum())}; added after the interim look, not pre-registered): kept "
             f"look {kl[never].mean():.1%} vs none {kn[never].mean():.1%}; better/worse {w_}/{l_}; fully untriggered "
             f"layouts {int(lay.sum())}: {m:+.1%} [{lo:+.1%}, {hi:+.1%}]")
  L += ["", "| size set (w x h mm) | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
  sizes = sorted({sz for d in D.values() for sz in d["size"]})
  for sz in sizes:
    cells = []
    for arm in ARMS:
      v = [D[(arm, s, r)]["kept"][[x == sz for x in D[(arm, s, r)]["size"]]] for s in SEEDS for r in REPS if (arm, s, r) in D]
      v = np.concatenate(v) if v else np.zeros(0)
      cells.append(f"{v.mean():.1%} (n={len(v)})" if len(v) else "-")
    L.append(f"| {sz} | " + " | ".join(cells) + " |")
  L.append("")
  (R / "report.md").write_text("\n".join(L) + "\n")
  print("\n".join(L))


if __name__ == "__main__":
  main()
