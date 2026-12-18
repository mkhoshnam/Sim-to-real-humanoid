"""Step 30 Phase 4 analysis: V19c vs frozen v17b in Isaac (edge layouts, fresh seeds 11000-11007, 3 repeats).

Pre-registered in NOTES.md (anchor step30-p4), written before any result. Unit: layout = instruction pair (env 2k, 2k+1)
of one seed; 256 layouts. Requests are averaged over the 3 repeats first; 95% CIs from a layout bootstrap (10,000
resamples, seed 0). Simulator state (orientations, contacts, positions) is used for scoring only.
P  (primary, registered): v19c_lr - v17b_lr both kept, look_raise with the legacy rule locked for both.
   BETTER if the CI lower bound > 0; POSITIVE (not significant) if the point > 0; otherwise NOT BETTER.
G  (guards, on the lr arms): both strict CI lower bound > -5 pp; fell difference <= +2 pp; pre-handoff disturbance
   (> 1 cm) difference <= +2 pp. Any violated guard blocks eligibility regardless of P.
A  (matched check): v19c_lra - v17b_lra, same metrics; descriptive. The sign must not reverse (point >= 0) before V19c
   can replace v17b inside the look_raise_abs reference system.
M  (mechanism, repeat 0 traces, descriptive): early tip (target tilt > 30 deg before its first lift), grasp-to-lift
   (lifted given the grasp point came within 4 cm), placed-then-lost, partner kept when one request failed.
L0 (MuJoCo static pusher, seeds 4-9 x 128, descriptive): the seed 1-3 drop (-3.1 pp success-ever) counts as
   replicated if success-ever <= -3 pp AND success-at-end <= -2 pp on these seeds.
Outcome labels only; promotion additionally needs the separate noise / lighting / physical perturbation checks.
Writes output/vla/q30i/report.md.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "output/vla/q30i"
SEEDS, REPS = tuple(range(11000, 11008)), (0, 1, 2)
ARMS = ("v17b_lr", "v19c_lr", "v17b_lra", "v19c_lra")
B = 10000
DT = 0.02
TIP30 = np.deg2rad(30)


def tilt(q):
  zz = 1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2)
  return np.arccos(np.clip(zz, -1, 1))


def metrics(j):
  ep, lg = j["episodes"], j["summary"]["look"]
  kept = np.array([e["success"] for e in ep], float)
  moved = np.array([e["other_moved"] for e in ep], float)
  pre = np.array([max(e["pre_handoff_disp"][:2]) if "pre_handoff_disp" in e else np.nan for e in ep])
  return dict(kept=kept, strict=kept * (1 - moved), fell=np.array([e["fell"] for e in ep], float), moved=moved,
              wrong=np.array([e["first_lifted"] >= 0 and e["first_lifted"] != e["target"] for e in ep], float),
              abst=np.array([l["final"] == "abstain" for l in lg], float),
              trig=np.array([l["trigger"] is not None for l in lg], float),
              pre1=np.where(np.isnan(pre), np.nan, pre > 0.01),
              tsucc=np.array([e["t_success"] if e["t_success"] is not None else np.nan for e in ep], float))


def mech(j, z):
  """Per-request mechanism labels from a repeat-0 trace (NaN for abstained requests)."""
  ow, oq, dg = z["obj_w"], z["obj_q"], z["d_g"]
  out = {k: [] for k in ("tip", "reach", "lift", "placed_lost", "kind")}
  for i, e in enumerate(j["episodes"]):
    if j["summary"]["look"][i]["final"] == "abstain":
      for k in out:
        out[k].append(np.nan if k != "kind" else "")
      continue
    t = e["target"]
    p, ti, d = ow[:, i, t], tilt(oq[:, i, t]), dg[:, i]
    dz = p[:, 2] - p[0, 2]
    lifted = dz > 0.03
    t_lift = int(np.argmax(lifted)) if lifted.any() else len(dz)
    out["tip"].append(float((ti[:t_lift] > TIP30).any()))
    out["reach"].append(float(d.min() < 0.04))
    out["lift"].append(float(lifted.any()) if d.min() < 0.04 else np.nan)
    out["placed_lost"].append(float(bool(e["placed_ever"]) and not e["success"]))
    obj = e["objects"][t]
    out["kind"].append(f"{obj['kind']} {round(obj['dims'][-1] * 1000)}mm")
  return {k: np.array(v, dtype=object if k == "kind" else float) for k, v in out.items()}


def boot(d, rng):
  d = np.asarray(d, float)
  d = d[~np.isnan(d)]
  n = len(d)
  m = d[rng.integers(0, n, (B, n))].mean(1)
  p = 2 * min((m <= 0).mean(), (m >= 0).mean())
  return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float(min(1.0, p))


def main():
  rng = np.random.default_rng(0)
  D, J, Mx, missing = {}, {}, {}, []
  for arm in ARMS:
    for s in SEEDS:
      for r in REPS:
        f = R / f"{arm}_{s}_r{r}.json"
        if not f.exists():
          missing.append(f.stem); continue
        J[(arm, s, r)] = json.loads(f.read_text())
        D[(arm, s, r)] = metrics(J[(arm, s, r)])
        tf = R / f"{arm}_{s}_r{r}_trace.npz"
        if r == 0 and tf.exists():
          z = np.load(tf)
          if "obj_q" in z.files:
            Mx[(arm, s)] = mech(J[(arm, s, r)], z)
  seeds = [s for s in SEEDS if all((a, s, r) in D for a in ARMS for r in REPS)]
  L = ["# Step 30 Phase 4: V19c vs v17b in Isaac (edge layouts, look_raise legacy and abs)", "",
       f"Fresh seeds {SEEDS[0]}-{SEEDS[-1]} (complete: {len(seeds)}), timing q28, --noise, 3 repeats per arm. "
       "Protocol: NOTES.md step30-p4. Simulator state is used for scoring only.", ""]
  if missing:
    L += [f"MISSING runs ({len(missing)}): {missing[:12]}{' ...' if len(missing) > 12 else ''}", ""]
  # protocol checks: no expert drive before the first decision, no stale release, rule as configured
  L += ["## Protocol checks", "", "| arm | runs | drive before 1st decision | stale releases | rule | export | check |",
        "|---|---|---|---|---|---|---|"]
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
    want = "legacy" if arm.endswith("_lr") else "abs"
    want_exp = {"v17b": "v17b5400", "v19c": "v19c6199"}[arm.split("_")[0]]
    ok = bool((pre == 0).all()) and rs == 0 and set(rules) == {want} and set(exps) == {want_exp}
    proto[arm] = ok
    L.append(f"| {arm} | {len(ks)} | {pre.sum():.0f} | {rs} | {dict(rules)} | {dict(exps)} | {'PASS' if ok else 'FAIL'} |")
  L.append("")
  if not seeds:
    (R / "report.md").write_text("\n".join(L) + "\n"); print("\n".join(L)); return

  def per_request(arm, key):
    return np.stack([np.nanmean(np.stack([D[(arm, s, r)][key] for r in REPS]), 0) for s in seeds])

  def both(arm, key="kept"):
    return np.stack([np.nanmean([D[(arm, s, r)][key].reshape(32, 2).min(1) for r in REPS], 0) for s in seeds])

  fmt = lambda x: f"{x[0]:+.1%} [{x[1]:+.1%}, {x[2]:+.1%}]"  # noqa: E731

  def d_both(a, b, key="kept"):
    return boot((both(a, key) - both(b, key)).reshape(-1), rng)

  def d_req(a, b, key="kept"):
    return boot((per_request(a, key) - per_request(b, key)).reshape(-1, 2).mean(1), rng)

  n_req = 64 * len(seeds)
  L += [f"## Outcomes ({n_req} requests, {n_req // 2} layouts per arm, means over 3 repeats)", "",
        "| arm | both kept | both strict | kept | abstained | triggered | wrong first lift | other moved | fell | "
        "pre-handoff >1 cm | median t success s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
  for arm in ARMS:
    pr = lambda k: np.nanmean(per_request(arm, k))  # noqa: E731
    ts = np.concatenate([D[(arm, s, r)]["tsucc"] for s in seeds for r in REPS])
    L.append(f"| {arm} | **{both(arm).mean():.1%}** | {both(arm, 'strict').mean():.1%} | {pr('kept'):.1%} | "
             f"{pr('abst'):.1%} | {pr('trig'):.1%} | {pr('wrong'):.1%} | {pr('moved'):.1%} | {pr('fell'):.1%} | "
             f"{pr('pre1'):.1%} | {np.nanmedian(ts) if np.isfinite(ts).any() else float('nan'):.2f} |")
  L.append("")
  # P + G
  P = d_both("v19c_lr", "v17b_lr")
  verdict = "BETTER" if P[1] > 0 else ("POSITIVE (not significant)" if P[0] > 0 else "NOT BETTER")
  g_strict = d_both("v19c_lr", "v17b_lr", "strict")
  g_fell = d_req("v19c_lr", "v17b_lr", "fell")
  g_pre = d_req("v19c_lr", "v17b_lr", "pre1")
  guards = {"both strict lower > -5 pp": g_strict[1] > -0.05, "fell diff <= +2 pp": g_fell[0] <= 0.02,
            "pre-handoff >1 cm diff <= +2 pp": g_pre[0] <= 0.02, "protocol": proto.get("v19c_lr") and proto.get("v17b_lr")}
  L += ["## P (primary) and guards: v19c_lr - v17b_lr", "",
        f"- both kept {fmt(P)} (p={P[3]:.4f}) -> **{verdict}**",
        f"- both strict {fmt(g_strict)}; kept {fmt(d_req('v19c_lr', 'v17b_lr'))}; fell {fmt(g_fell)}; "
        f"pre-handoff >1 cm {fmt(g_pre)}; wrong first lift {fmt(d_req('v19c_lr', 'v17b_lr', 'wrong'))}; "
        f"other moved {fmt(d_req('v19c_lr', 'v17b_lr', 'moved'))}",
        "- guards: " + "; ".join(f"{k}: {'ok' if v else 'VIOLATED'}" for k, v in guards.items()),
        f"- eligible for the robustness checks: {verdict == 'BETTER' and all(guards.values())}", ""]
  A = d_both("v19c_lra", "v17b_lra")
  L += ["## A (matched check under look_raise_abs): v19c_lra - v17b_lra", "",
        f"- both kept {fmt(A)} (p={A[3]:.4f}); sign kept: {A[0] >= 0}",
        f"- both strict {fmt(d_both('v19c_lra', 'v17b_lra', 'strict'))}; kept {fmt(d_req('v19c_lra', 'v17b_lra'))}; "
        f"fell {fmt(d_req('v19c_lra', 'v17b_lra', 'fell'))}; pre-handoff >1 cm {fmt(d_req('v19c_lra', 'v17b_lra', 'pre1'))}",
        f"- descriptive, controller within policy: v17b lra - lr {fmt(d_both('v17b_lra', 'v17b_lr'))}; "
        f"v19c lra - lr {fmt(d_both('v19c_lra', 'v19c_lr'))}", ""]
  # paired layout wins/losses (rep-averaged both kept)
  L += ["## Paired layouts (both kept averaged over repeats)", "", "| comparison | candidate higher | equal | baseline higher |",
        "|---|---|---|---|"]
  for a, b in (("v19c_lr", "v17b_lr"), ("v19c_lra", "v17b_lra")):
    d = (both(a) - both(b)).reshape(-1)
    L.append(f"| {a} - {b} | {(d > 1e-9).sum()} | {(np.abs(d) <= 1e-9).sum()} | {(d < -1e-9).sum()} |")
  L.append("")
  # M: mechanism from repeat-0 traces
  L += ["## M (mechanism, repeat 0 traces, non-abstained requests; simulator state for scoring only)", "",
        "| arm | traces | early tip (>30 deg before lift) | reached (<4 cm) | lifted given reached | placed then lost | "
        "partner kept when one failed |", "|---|---|---|---|---|---|---|"]
  for arm in ARMS:
    ms = [Mx[(arm, s)] for s in seeds if (arm, s) in Mx]
    if not ms:
      continue
    cat = {k: np.concatenate([m[k] for m in ms]) for k in ms[0]}
    k0 = np.concatenate([D[(arm, s, 0)]["kept"].reshape(32, 2) for s in seeds if (arm, s) in Mx])
    one = k0.sum(1) == 1
    L.append(f"| {arm} | {len(ms)} | {np.nanmean(cat['tip']):.1%} | {np.nanmean(cat['reach']):.1%} | "
             f"{np.nanmean(cat['lift']):.1%} | {np.nanmean(cat['placed_lost']):.1%} | "
             f"{one.sum()} of {(k0.sum(1) < 2).sum()} failed layouts |")
  L.append("")
  L += ["Early tip by target (rate, n):", "", "| target | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
  kinds = sorted({k for m in Mx.values() for k in m["kind"] if k})
  for kd in kinds:
    row = []
    for arm in ARMS:
      ms = [Mx[(arm, s)] for s in seeds if (arm, s) in Mx]
      t = np.concatenate([m["tip"][m["kind"] == kd] for m in ms]) if ms else np.array([])
      row.append(f"{np.nanmean(t):.1%} ({len(t)})" if len(t) else "-")
    L.append(f"| {kd} | " + " | ".join(row) + " |")
  L.append("")
  # L0: MuJoCo static pusher, seeds 4-9
  l0 = {}
  for p in ("v17b", "v19c"):
    rows = [json.loads(f.read_text()) for f in sorted((R / "l0").glob(f"{p}_s*.json"))]
    if rows:
      l0[p] = rows
  if len(l0) == 2:
    keys = ("success", "success_at_end", "grasped", "lifted", "fell")
    L += [f"## L0 (MuJoCo static pusher, seeds 4-9, 128 envs each; runs: v17b {len(l0['v17b'])}, v19c {len(l0['v19c'])})", "",
          "| metric | v17b | v19c | diff pp |", "|---|---|---|---|"]
    mean = {p: {k: float(np.mean([r[k] for r in l0[p]])) for k in keys} for p in l0}
    for k in keys:
      L.append(f"| {k} | {mean['v17b'][k]:.2%} | {mean['v19c'][k]:.2%} | {100 * (mean['v19c'][k] - mean['v17b'][k]):+.2f} |")
    fb = sorted(l0["v17b"][0]["failure_breakdown"])
    for k in fb:
      a = np.mean([r["failure_breakdown"][k] for r in l0["v17b"]]); b = np.mean([r["failure_breakdown"][k] for r in l0["v19c"]])
      L.append(f"| failure: {k} | {a:.2%} | {b:.2%} | {100 * (b - a):+.2f} |")
    rep = (mean["v19c"]["success"] - mean["v17b"]["success"] <= -0.03 and
           mean["v19c"]["success_at_end"] - mean["v17b"]["success_at_end"] <= -0.02)
    L += ["", f"- seed 1-3 L0 drop replicated (success-ever <= -3 pp and at end <= -2 pp): {rep}", ""]
  (R / "report.md").write_text("\n".join(L) + "\n")
  print("\n".join(L))


if __name__ == "__main__":
  main()
