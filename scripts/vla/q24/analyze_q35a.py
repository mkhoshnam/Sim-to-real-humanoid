"""Step 35A (offline, CPU): separate the grip closing rate from the opening rate. Registered protocol: NOTES.md #step35a.

Layout seed 4, frozen v17b 5400, 4 objects, conditions base / c07 / c13 / o07 / o13 / b07 / b13 (closing, opening scale of
the grip rate limit), 3 runs per condition and engine. Offline simulator state only.
Outcomes: stable (31B.3 common stable finish, primary), lift_hold (object >= 3 cm above its start for >= 100 ms while alive,
registered mechanism measure), lift3 (ever >= 3 cm), kept, topple.
Contrasts per engine: close = c13 - c07, open = o13 - o07, both = b13 - b07; cross-engine C_x = MuJoCo - Isaac.
Intervals: paired bootstrap over layout indices (shared across objects, conditions, runs and engines).
Rate check: largest per-step rise (closing) and fall (opening) of the commanded hand target, relative to base.

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q35a.py [--boot 2000] [--out output/vla/q35/report_a]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "output/vla/q35/report_a"))
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--adir", default=str(ROOT / "output/vla/q35/a"))
ap.add_argument("--seed", type=int, default=4)
args = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q34 as Q4  # noqa: E402
sys.argv = _argv

E = Path(args.adir)
SD = f"s{args.seed}"
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
CONDS = ["base", "c07", "c13", "o07", "o13", "b07", "b13"]
RATES = {"base": (1.0, 1.0), "c07": (0.7, 1.0), "c13": (1.3, 1.0), "o07": (1.0, 0.7), "o13": (1.0, 1.3), "b07": (0.7, 0.7),
         "b13": (1.3, 1.3)}
ENGS = ["mj", "is"]
OUTC = ("stable", "lift_hold", "lift3", "kept", "topple")
CONTRASTS = {"close": ("c13", "c07"), "open": ("o13", "o07"), "both": ("b13", "b07")}
RISE, HOLD = 0.03, 5  # 3 cm, 5 control steps = 100 ms at 50 Hz
RNG = np.random.default_rng(3501)
N = 128


def ci(x):
  return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def lift_labels(d):
  al = d["alive"]
  dz = d["obj_pos"][..., 2] - d["obj_pos"][0, :, 2]
  up = (dz >= RISE) & al
  lift3 = up.any(0)
  run = np.zeros(up.shape[1], int)
  best = np.zeros(up.shape[1], int)
  for t in range(up.shape[0]):
    run = np.where(up[t], run + 1, 0)
    best = np.maximum(best, run)
  return lift3, best >= HOLD


def rate_steps(d):
  """Largest per-step rise and fall of the commanded hand target on its widest joint, in units of that joint's range."""
  h = d["hand_tgt"]
  al = d["alive"]
  j = int(np.argmax(h.max((0, 1)) - h.min((0, 1))))
  rng = float(h[..., j].max() - h[..., j].min())
  if rng <= 0:
    return np.nan, np.nan
  s0 = np.sign(h[..., j][al].mean() - h[0, :, j].mean()) or 1.0  # hands start open: closing moves away from step 0
  dh = s0 * np.diff(h[..., j], axis=0) / rng
  # drop each env's last alive step: MuJoCo logs the post-reset (open) hand target there
  dh = dh[:-1][al[:-2] & al[1:-1] & al[2:]]
  return float(dh.max()), float(-dh.min())


def main():
  OUT = Path(args.out)
  OUT.mkdir(parents=True, exist_ok=True)
  check = {}
  for obj in OBJS:
    ref = np.load(E / f"mj_base_{obj}_{SD}_r1_init.npz")
    for c in CONDS[1:]:
      f = E / f"mj_{c}_{obj}_{SD}_r1_init.npz"
      if f.exists():
        d = np.load(f)
        check[f"{c}/{obj}"] = max(float(np.abs(d[k] - ref[k]).max()) for k in ref.files)
  ref0 = np.load(E / f"mj_base_cyl46x70_{SD}_r1_init.npz")
  for obj in OBJS[1:]:
    d = np.load(E / f"mj_base_{obj}_{SD}_r1_init.npz")
    check[f"xy_vs_cyl46x70/{obj}"] = float(np.abs(d["init_cube_pos"][:, :2] - ref0["init_cube_pos"][:, :2]).max())
  Y, RS, missing = {}, {}, []
  for e in ENGS:
    for c in CONDS:
      for obj in OBJS:
        plate_xy = np.load(E / f"mj_base_{obj}_{SD}_r1_init.npz")["init_plate_pos"][:, :2]
        rows = {k: [] for k in OUTC}
        for r in (1, 2, 3):
          f = E / f"{e}_{c}_{obj}_{SD}_r{r}_trace.npz"
          if not f.exists():
            missing.append(f.name)
            continue
          o, d = Q4.outcomes(f, e, plate_xy)
          o["lift3"], o["lift_hold"] = lift_labels(d)
          for k in OUTC:
            rows[k].append(o[k])
          RS.setdefault(e, {}).setdefault(c, []).append(rate_steps(d))
        if rows["stable"]:
          Y.setdefault(e, {}).setdefault(c, {})[obj] = {k: np.stack(v).astype(float) for k, v in rows.items()}
  B = RNG.integers(0, N, (args.boot, N))
  f_ = lambda v, cc: f"{100 * v:+.1f} [{100 * cc[0]:+.1f}, {100 * cc[1]:+.1f}]"  # noqa: E731
  S = {"layout_check": check, "missing": missing, "rate_check": {}, "rates": {}, "effects": {}, "contrasts": {},
       "hypotheses": {}, "regret": {}, "base_excess": {}}
  L = ["# Step 35A: grip closing rate vs opening rate in MuJoCo and Isaac", "",
       f"Registered protocol: NOTES.md #step35a. Layout seed {args.seed}, frozen v17b 5400, 128 layouts per object, 3 runs "
       "per condition and engine. Offline labels only. Effects in pp; pooled = equal-weight mean of the four objects. "
       "Brackets: 95% paired bootstrap over layouts.", "",
       f"Layout check (max abs difference of start files): {max(check.values()) if check else 'n/a'}. "
       f"Missing traces: {len(missing)}.", ""]
  # rate check
  L += ["## Rate check (largest per-step closing / opening move of the hand target, relative to base)", "",
        "| condition | set close / open | MuJoCo close / open | Isaac close / open |", "|---|---|---|---|"]
  for c in CONDS:
    cells = []
    for e in ENGS:
      if c not in RS.get(e, {}) or "base" not in RS.get(e, {}):
        cells.append("n/a")
        continue
      b = np.nanmedian(np.array(RS[e]["base"]), 0)
      x = np.nanmedian(np.array(RS[e][c]), 0)
      S["rate_check"][f"{e}/{c}"] = [float(x[0] / b[0]), float(x[1] / b[1])]
      cells.append(f"{x[0] / b[0]:.2f} / {x[1] / b[1]:.2f}")
    L.append(f"| {c} | {RATES[c][0]} / {RATES[c][1]} | {cells[0]} | {cells[1]} |")
  L.append("")

  def P(e, c, obj, k):
    return Y[e][c][obj][k].mean(0)

  def have(c):
    return all(c in Y.get(e, {}) and all(o in Y[e][c] for o in OBJS) for e in ENGS)

  def pair(k, objs, ca, cb):  # per-layout effect ca - cb in each engine
    dm = np.mean([P("mj", ca, x, k) - P("mj", cb, x, k) for x in objs], 0)
    di = np.mean([P("is", ca, x, k) - P("is", cb, x, k) for x in objs], 0)
    return dm, di

  def summ(dm, di):
    bm, bi = dm[B].mean(1), di[B].mean(1)
    return dict(mj=float(dm.mean()), mj_ci=ci(bm), is_=float(di.mean()), is_ci=ci(bi), diff=float(dm.mean() - di.mean()),
                diff_ci=ci(bm - bi)), bm - bi

  for k in OUTC:
    L += [f"## {k}", "", "Rates %:", "", "| condition | " + " | ".join(f"{o} MJ / IS" for o in OBJS) + " | pooled MJ / IS |",
          "|---|" + "---|" * (len(OBJS) + 1)]
    for c in CONDS:
      if not have(c):
        continue
      cells = [f"{100 * P('mj', c, o, k).mean():.1f} / {100 * P('is', c, o, k).mean():.1f}" for o in OBJS]
      pm = np.mean([P("mj", c, o, k).mean() for o in OBJS])
      pi = np.mean([P("is", c, o, k).mean() for o in OBJS])
      S["rates"][f"{k}/{c}"] = {"mj": float(pm), "is": float(pi)}
      L.append(f"| {c} | " + " | ".join(cells) + f" | {100 * pm:.1f} / {100 * pi:.1f} |")
    L += ["", "Rate contrasts (fast minus slow), pp:", "", "| contrast | object | MuJoCo | Isaac | MuJoCo minus Isaac |",
          "|---|---|---|---|---|"]
    BD = {}
    for name, (ca, cb) in CONTRASTS.items():
      if not (have(ca) and have(cb)):
        continue
      for o in OBJS + ["pooled"]:
        r, bd = summ(*pair(k, OBJS if o == "pooled" else [o], ca, cb))
        S["contrasts"][f"{k}/{name}/{o}"] = r
        if o == "pooled":
          BD[name] = bd
        L.append(f"| {name} ({ca} - {cb}) | {o} | {f_(r['mj'], r['mj_ci'])} | {f_(r['is_'], r['is_ci'])} | "
                 f"{f_(r['diff'], r['diff_ci'])} |")
    if {"close", "open", "both"} <= BD.keys():
      cc, co, cb_ = (S["contrasts"][f"{k}/{n}/pooled"]["diff"] for n in ("close", "open", "both"))
      dco = co - cc
      bdco = BD["open"] - BD["close"]
      add = cc + co - cb_
      badd = BD["close"] + BD["open"] - BD["both"]
      S["contrasts"][f"{k}/open_minus_close"] = dict(v=float(dco), ci=ci(bdco))
      S["contrasts"][f"{k}/additivity"] = dict(v=float(add), ci=ci(badd))
      L += ["", f"C_open - C_close (pooled): {f_(dco, ci(bdco))}. Additivity C_close + C_open - C_both: {f_(add, ci(badd))}."]
      if k in ("stable", "lift_hold"):
        crc = S["contrasts"][f"{k}/close/pooled"]
        h = dict(C_close=crc["diff"], C_close_ci=crc["diff_ci"], open_minus_close=float(dco), open_minus_close_ci=ci(bdco))
        h["pass"] = bool(crc["diff"] <= -0.05 and crc["diff_ci"][1] < 0 and ci(bdco)[0] > 0)
        S["hypotheses"]["H1" if k == "stable" else "H3"] = h
        if k == "stable":
          crb = S["contrasts"]["stable/both/pooled"]
          S["hypotheses"]["H2"] = dict(C_both=crb["diff"], C_both_ci=crb["diff_ci"],
                                       **{"pass": bool(crb["diff"] <= -0.05 and crb["diff_ci"][1] < 0)})
    L += ["", "Effects vs base, pp:", "", "| condition | object | MuJoCo | Isaac | MuJoCo minus Isaac |", "|---|---|---|---|---|"]
    for c in CONDS[1:]:
      if not have(c):
        continue
      for o in OBJS + ["pooled"]:
        r, _ = summ(*pair(k, OBJS if o == "pooled" else [o], c, "base"))
        S["effects"][f"{k}/{c}/{o}"] = r
        L.append(f"| {c} | {o} | {f_(r['mj'], r['mj_ci'])} | {f_(r['is_'], r['is_ci'])} | {f_(r['diff'], r['diff_ci'])} |")
    if k in ("stable", "kept", "topple") and all(have(c) for c in CONDS):
      sign = -1.0 if k == "topple" else 1.0
      L += ["", "Selection regret over the 7 conditions, pp:", "", "| scope | picked by MuJoCo | Isaac best | regret in Isaac | "
            "picked by Isaac | MuJoCo best | regret in MuJoCo |", "|---|---|---|---|---|---|---|"]
      for o in OBJS + ["pooled"]:
        objs = OBJS if o == "pooled" else [o]
        M = {e: np.stack([np.mean([P(e, c, x, k) for x in objs], 0) for c in CONDS]) for e in ENGS}

        def reg(m, i):
          vm, vi = sign * m.mean(1), sign * i.mean(1)
          pk = int(np.argmax(vm))
          return pk, int(np.argmax(vi)), float(vi.max() - vi[pk])
        pk_m, best_i, r_i = reg(M["mj"], M["is"])
        pk_i, best_m, r_m = reg(M["is"], M["mj"])
        bri = ci(np.array([reg(M["mj"][:, b], M["is"][:, b])[2] for b in B]))
        brm = ci(np.array([reg(M["is"][:, b], M["mj"][:, b])[2] for b in B]))
        S["regret"][f"{k}/{o}"] = dict(picked_by_mj=CONDS[pk_m], is_best=CONDS[best_i], regret_is=r_i, regret_is_ci=bri,
                                       picked_by_is=CONDS[pk_i], mj_best=CONDS[best_m], regret_mj=r_m, regret_mj_ci=brm)
        L.append(f"| {o} | {CONDS[pk_m]} | {CONDS[best_i]} | {100 * r_i:.1f} [{100 * bri[0]:.1f}, {100 * bri[1]:.1f}] | "
                 f"{CONDS[pk_i]} | {CONDS[best_m]} | {100 * r_m:.1f} [{100 * brm[0]:.1f}, {100 * brm[1]:.1f}] |")
    if have("base"):
      L += ["", "Per-trial excess disagreement on base, pp:", ""]
      for o in OBJS:
        a, b = Y["mj"]["base"][o][k], Y["is"]["base"][o][k]
        ex, _ = Q4.excess_ci(a.mean(0), b.mean(0), a.shape[0], b.shape[0], args.boot)
        S["base_excess"][f"{k}/{o}"] = ex
        L.append(f"- {o}: within MJ {100 * ex['within_a']:.1f}%, within IS {100 * ex['within_b']:.1f}%, cross "
                 f"{100 * ex['cross']:.1f}%, excess {100 * ex['excess']:+.1f} [{100 * ex['lo']:+.1f}, {100 * ex['hi']:+.1f}]")
    L.append("")
  L += ["## Registered hypotheses", ""]
  for h, v in S["hypotheses"].items():
    L.append(f"- {h}: {'PASS' if v['pass'] else 'not confirmed'} — " +
             ", ".join(f"{kk} {100 * vv:+.1f}" if isinstance(vv, float) else f"{kk} [{100 * vv[0]:+.1f}, {100 * vv[1]:+.1f}]"
                       for kk, vv in v.items() if kk != "pass"))
  (OUT / "report.md").write_text("\n".join(L) + "\n")
  (OUT / "summary.json").write_text(json.dumps(S, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
