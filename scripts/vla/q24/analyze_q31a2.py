"""Step 31A2: robustness of the task-done hold under four separate stresses (v17b + look_raise_abs, hold off / on).

Pre-registered in NOTES.md (anchor step31a2), written before any result. Fresh seeds 11200-11207, 2 repeats per arm.
Unit: layout (instruction pair), repeats averaged first, 95% CIs from a layout bootstrap (10,000 resamples, seed 0).
Simulator state is used for scoring only.
Per stress S (cam, light, phys, occl), S_h - S_n:
  PASS if both kept CI lower bound > -5 pp, both strict CI lower bound > -5 pp, falls difference point <= +2 pp and
  the protocol checks pass. The hold counts as robust only if every stress passes; no averaging across stresses.
  STOP FOR DIAGNOSIS (reported, not a pass/fail input) if live wrong-track holds or holds before any expert drive recur.
Trigger diagnostics use each episode's term_step: a firing counts as live only if it came before scoring ended.
  live firing, never placed; ... of those, target never lifted (evaluator lift); firing before the first expert drive;
  wrong-track hold (repeat 0 traces: the camera estimate at firing, in the world frame via the recorded pelvis pose, is
  within 5 cm of a non-target object and over 8 cm from the target); latency from the first true success.
Tall cylinder (46 x 70 mm) kept counts per arm; occlusion: kept for requests whose window started before the first true
success vs after.
Writes output/vla/q31a2/report.md.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_q30i import boot, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "output/vla/q31a2"
SEEDS, REPS = tuple(range(11200, 11208)), (0, 1)
STRESSES = ("cam", "light", "phys", "occl")
FLAGS = {"cam": dict(cam_lat_extra=3, cam_drop=0.2), "light": dict(light=250.0), "phys": dict(arm_kp_scale=0.7),
         "occl": dict(occlude=1.0)}
DT = 0.02


def qrot(q, v):
  w, x, y, z = q
  u = np.array([x, y, z])
  return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def tall(e):
  o = e["objects"][e["target"]]
  return o["kind"] == "cylinder" and round(o["dims"][-1], 3) == 0.070


def main():
  rng = np.random.default_rng(0)
  arms = [f"{s}_{m}" for s in STRESSES for m in ("n", "h")]
  D, J, missing = {}, {}, []
  for arm in arms:
    for s in SEEDS:
      for r in REPS:
        f = R / f"{arm}_{s}_r{r}.json"
        if not f.exists():
          missing.append(f.stem); continue
        J[(arm, s, r)] = json.loads(f.read_text())
        D[(arm, s, r)] = metrics(J[(arm, s, r)])
  L = ["# Step 31A2: robustness of the task-done hold (v17b + look_raise_abs)", "",
       f"Fresh seeds {SEEDS[0]}-{SEEDS[-1]}, 2 repeats per arm, --noise in every arm. Protocol: NOTES.md step31a2. "
       "Simulator state is used for scoring only.", ""]
  if missing:
    L += [f"MISSING runs ({len(missing)}): {missing[:12]}{' ...' if len(missing) > 12 else ''}", ""]
  # protocol: no early drive, no stale release, abs rule, v17b export, hold as configured, stress settings recorded
  L += ["## Protocol checks", "", "| arm | runs | drive before 1st decision | stale releases | rule / export | hold | stress settings | check |",
        "|---|---|---|---|---|---|---|---|"]
  proto = {}
  for arm in arms:
    st, mode = arm.split("_")
    ks = [k for k in J if k[0] == arm]
    if not ks:
      continue
    au = [J[k]["summary"]["timing_audit"] for k in ks]
    pre = np.concatenate([a["drive_pre"] for a in au])
    rs = int(sum(sum(a["releases_stale"]) for a in au))
    rules = Counter((J[k]["summary"].get("rule"), Path(str(J[k]["summary"].get("export"))).name) for k in ks)
    hold = Counter("done_hold" in J[k]["summary"] for k in ks)
    sset = [J[k]["summary"].get("stress", {}) for k in ks]
    s_ok = all(all(x.get(kk) == vv for kk, vv in FLAGS[st].items()) for x in sset)
    other = {"cam_lat_extra": 0, "cam_drop": 0.0, "occlude": 0.0, "arm_kp_scale": 1.0, "light": 500.0}
    s_ok &= all(all(x.get(kk) == vv for kk, vv in other.items() if kk not in FLAGS[st]) for x in sset)
    ok = (bool((pre == 0).all()) and rs == 0 and set(rules) == {("abs", "v17b5400")} and set(hold) == {mode == "h"} and s_ok)
    proto[arm] = ok
    L.append(f"| {arm} | {len(ks)} | {pre.sum():.0f} | {rs} | {dict(rules)} | {dict(hold)} | {s_ok} | {'PASS' if ok else 'FAIL'} |")
  L.append("")
  seeds = [s for s in SEEDS if all((a, s, r) in D for a in arms for r in REPS)]
  if not seeds:
    (R / "report.md").write_text("\n".join(L) + "\n"); print("\n".join(L)); return

  def per_request(arm, key):
    return np.stack([np.nanmean(np.stack([D[(arm, s, r)][key] for r in REPS]), 0) for s in seeds])

  def both(arm, key="kept"):
    return np.stack([np.nanmean([D[(arm, s, r)][key].reshape(32, 2).min(1) for r in REPS], 0) for s in seeds])

  fmt = lambda x: f"{x[0]:+.1%} [{x[1]:+.1%}, {x[2]:+.1%}]"  # noqa: E731
  d_both = lambda a, b, k="kept": boot((both(a, k) - both(b, k)).reshape(-1), rng)  # noqa: E731
  d_req = lambda a, b, k="kept": boot((per_request(a, k) - per_request(b, k)).reshape(-1, 2).mean(1), rng)  # noqa: E731

  L += [f"## Outcomes ({64 * len(seeds)} requests, {32 * len(seeds)} layouts per arm, means over 2 repeats)", "",
        "| arm | both kept | both strict | kept | abstained | wrong first lift | other moved | fell | pre-handoff >1 cm |",
        "|---|---|---|---|---|---|---|---|---|"]
  for arm in arms:
    pr = lambda k: np.nanmean(per_request(arm, k))  # noqa: E731
    L.append(f"| {arm} | **{both(arm).mean():.1%}** | {both(arm, 'strict').mean():.1%} | {pr('kept'):.1%} | {pr('abst'):.1%} | "
             f"{pr('wrong'):.1%} | {pr('moved'):.1%} | {pr('fell'):.1%} | {pr('pre1'):.1%} |")
  L.append("")
  # verdicts
  L += ["## Verdict per stress: hold - no hold", "", "| stress | both kept | both strict | fell | kept | verdict |",
        "|---|---|---|---|---|---|"]
  allpass = True
  for st in STRESSES:
    a, b = f"{st}_h", f"{st}_n"
    bk, bs, fl = d_both(a, b), d_both(a, b, "strict"), d_req(a, b, "fell")
    ok = bk[1] > -0.05 and bs[1] > -0.05 and fl[0] <= 0.02 and proto.get(a) and proto.get(b)
    allpass &= bool(ok)
    why = [] if ok else [n for n, c in (("both kept", bk[1] > -0.05), ("strict", bs[1] > -0.05), ("falls", fl[0] <= 0.02),
                                        ("protocol", bool(proto.get(a) and proto.get(b)))) if not c]
    L.append(f"| {st} | {fmt(bk)} | {fmt(bs)} | {fmt(fl)} | {fmt(d_req(a, b))} | **{'PASS' if ok else 'FAIL: ' + ', '.join(why)}** |")
  L += ["", f"- hold robust across all four stresses: **{allpass}**", ""]
  # counts and trigger diagnostics
  L += ["## Counts and trigger diagnostics (all repeats; live = before scoring ended)", "",
        "| arm | requests | placed ever | kept | placed, lost with fall | placed, lost without fall | falls without prior placement | "
        "live firings | live, never placed | ... target never lifted | firing before first expert drive | latency p50 / p90 s | "
        "placed, no live firing | tall cylinder kept |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
  for arm in arms:
    c = Counter(); lat = []
    for s in seeds:
      for r in REPS:
        j = J[(arm, s, r)]
        fd = j["summary"]["timing_audit"]["first_drive"]
        for i, e in enumerate(j["episodes"]):
          c["n"] += 1; pl, k, f = e["placed_ever"], e["success"], e["fell"]
          c["pl"] += pl; c["k"] += k; c["lf"] += pl and not k and f; c["lnf"] += pl and not k and not f; c["ef"] += f and not pl
          if tall(e):
            c["tn"] += 1; c["tk"] += k
          ds, ts = e.get("done_step", -1), e.get("term_step", -1)
          live = ds >= 0 and (ts < 0 or ds < ts)
          if live:
            c["live"] += 1
            c["early"] += fd[i] < 0 or ds < fd[i]
            if pl:
              lat.append((ds - (round(e["t_success"] / DT) - 1)) * DT)
            else:
              c["ln"] += 1; c["lnl"] += not e["lifted"]
          elif pl and "done_step" in e:
            c["miss"] += 1
    ls = f"{np.median(lat):.2f} / {np.percentile(lat, 90):.2f}" if lat else "-"
    L.append(f"| {arm} | {c['n']} | {c['pl']} | {c['k']} | {c['lf']} | {c['lnf']} | {c['ef']} | {c['live']} | {c['ln']} | {c['lnl']} | "
             f"{c['early']} | {ls} | {c['miss']} | {c['tk']}/{c['tn']} |")
  L.append("")
  # wrong-track holds (repeat 0 traces, hold arms)
  L += ["## Wrong-track holds (repeat 0 traces, live firings)", "",
        "| arm | live firings | estimate near another object and far from the target | ... in kept requests | ... in never-placed requests |",
        "|---|---|---|---|---|"]
  for st in STRESSES:
    arm = f"{st}_h"; c = Counter()
    for s in seeds:
      tf = R / f"{arm}_{s}_r0_trace.npz"
      if not tf.exists():
        continue
      j = J[(arm, s, 0)]; z = np.load(tf)
      for i, e in enumerate(j["episodes"]):
        ds, ts = e.get("done_step", -1), e.get("term_step", -1)
        if ds < 0 or (0 <= ts <= ds):
          continue
        c["n"] += 1
        p0 = max(ds - 1, 0)
        est = z["root_w"][p0, i] + qrot(z["root_q"][p0, i], z["obs"][ds, i, 50:53].astype(float))
        objs = z["obj_w"][ds, i]
        dist = np.linalg.norm(objs - est, axis=1)
        t = e["target"]
        others = [k for k in range(len(e["objects"])) if k != t]
        wrong = dist[t] > 0.08 and any(dist[k] < 0.05 for k in others)
        c["w"] += wrong; c["wk"] += wrong and e["success"]; c["wn"] += wrong and not e["placed_ever"]
    L.append(f"| {arm} | {c['n']} | {c['w']} | {c['wk']} | {c['wn']} |")
  L.append("")
  # occlusion: window before vs after the first true success
  L += ["## Occlusion timing (occl arms, all repeats)", "", "| arm | window started before first success (or never placed): kept / n | "
        "window started after first success: kept / n |", "|---|---|---|"]
  for arm in ("occl_n", "occl_h"):
    c = Counter()
    for s in seeds:
      for r in REPS:
        for e in J[(arm, s, r)]["episodes"]:
          t0 = e.get("occlude_t0")
          if t0 is None:
            continue
          after = e["placed_ever"] and t0 >= e["t_success"]
          c["an" if after else "bn"] += 1; c["ak" if after else "bk"] += e["success"]
    L.append(f"| {arm} | {c['bk']} / {c['bn']} | {c['ak']} / {c['an']} |")
  L.append("")
  L += ["## Paired layouts (both kept averaged over repeats)", "", "| stress | hold higher | equal | no hold higher |", "|---|---|---|---|"]
  for st in STRESSES:
    d = (both(f"{st}_h") - both(f"{st}_n")).reshape(-1)
    L.append(f"| {st} | {(d > 1e-9).sum()} | {(np.abs(d) <= 1e-9).sum()} | {(d < -1e-9).sum()} |")
  L.append("")
  (R / "report.md").write_text("\n".join(L) + "\n")
  print("\n".join(L))


if __name__ == "__main__":
  main()
