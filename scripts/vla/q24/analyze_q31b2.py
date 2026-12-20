"""Step 31B.2 offline analysis: matched MuJoCo / Isaac single-object grasp traces (CPU only).

Sim state is used here for OFFLINE diagnosis only (never fed to a policy or controller).
Pairs: <dir>/mj_<tag>_trace.npz (mj_grasp_q31b.py) and <dir>/is_<tag>_trace.npz (run_policy.py --trace),
both started from the same saved start states (<dir>/mj_<tag>_init.npz).

Per env and engine:
  first hand-object contact (time, which group: thumb / fingers / palm), pinch height on the object,
  approach speed and lateral alignment at contact, physical vs commanded finger closure,
  object slide and tilt between contact and lift, tip > 30 deg before the 3 cm rise, lift / success / kept / floor,
  and cross-engine divergence of the same env before contact (wrist position, camera estimate, joints).

usage: analyze_q31b2.py --dir output/vla/q31b2/runs --tags v17b_cyl46x70_s1 ... --out output/vla/q31b2/report
"""
import argparse
import json
from pathlib import Path

import numpy as np

DT = 0.02
RISE = 0.03          # lift instant: object 3 cm above its start height
TIP = 30.0           # deg
F_TH = 1.0           # N, Isaac contact threshold per link
GROUPS = ("thumb", "fingers", "palm")
IS_GROUP = {"thumb": [0, 1], "fingers": [2, 3, 4, 5], "palm": [6]}   # order of run_policy HC_LINKS


def tilt_deg(q):  # quat wxyz -> angle between body z and world z
  x, y = q[..., 1], q[..., 2]
  return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def load(path, engine):
  d = dict(np.load(path, allow_pickle=True))
  if engine == "mj":
    # mjlab auto-resets inside step(): the pose recorded at an env's done step (its last alive step, including the
    # time-out) already belongs to the next episode. Contacts, d_g and success come from the task cache computed
    # before the reset, but poses do not: drop that step.
    al = d["alive"].copy()
    te = al.sum(0)
    al[np.maximum(te - 1, 0), np.arange(al.shape[1])] = False
    d["alive"] = al
    c = np.stack([d["c_thumb"], d["c_fing"], d["c_palm"]], -1)
  else:
    f = d["hand_force"]
    c = np.stack([(f[..., IS_GROUP[g]] > F_TH).any(-1) for g in GROUPS], -1)
  d["contact"] = c                                  # (T, N, 3) bool
  return d


def first(mask, axis=0):  # first True index along axis, -1 if none
  i = mask.argmax(axis)
  return np.where(mask.any(axis), i, -1)


def per_env(d):
  T, N = d["alive"].shape
  al = d["alive"]
  # an env that terminates is masked from the step after it ended: cut every series at its last alive step
  op, oq, tips, c = d["obj_pos"], d["obj_quat"], d["tips"], d["contact"] & al[..., None]
  th, hh = d["table_h"], float(d["half_h"])
  H = 2 * hh
  z0 = op[0, :, 2]
  dz = op[..., 2] - z0
  tl = tilt_deg(oq)
  rows = []
  for e in range(N):
    a = al[:, e]
    te = int(a.sum())                               # alive steps (alive is a prefix)
    r = {"env": e}
    rise = np.where((dz[:te, e] > RISE))[0]
    t_rise = int(rise[0]) if len(rise) else -1
    r["lifted"] = t_rise >= 0
    pre = slice(0, t_rise if t_rise >= 0 else te)
    r["tip_pre_lift"] = bool((tl[pre, e] > TIP).any())
    r["floor"] = bool((op[:te, e, 2] < th[e] - 0.10).any())
    anyc = c[:te, e].any(-1)
    tc = int(np.argmax(anyc)) if anyc.any() else -1
    r["t_contact"] = tc * DT if tc >= 0 else None
    r["t_rise"] = t_rise * DT if t_rise >= 0 else None
    r["contacted"] = tc >= 0
    for g_i, g in enumerate(GROUPS):
      fc = c[:te, e, g_i]
      r[f"t_{g}"] = int(np.argmax(fc)) * DT if fc.any() else None
    if tc >= 0:
      r["first_group"] = "+".join(g for g_i, g in enumerate(GROUPS) if c[tc, e, g_i])
      # pinch point: between thumb_2 and the mean of index_1 / middle_1 (link origins)
      thb, fng, wr = tips[tc, e, 0], tips[tc, e, 1:3].mean(0), tips[tc, e, 3]
      pin = (thb + fng) / 2
      r["pinch_h_frac"] = float((pin[2] - th[e]) / H)            # 0 = table, 1 = object top
      r["thumb_h_frac"] = float((thb[2] - th[e]) / H)
      r["fing_h_frac"] = float((fng[2] - th[e]) / H)
      r["lat_off_cm"] = float(100 * np.linalg.norm(pin[:2] - op[tc, e, :2]))
      k0 = max(tc - 5, 0)
      r["approach_cms"] = float(100 * np.linalg.norm(tips[tc, e, 3] - tips[k0, e, 3]) / max((tc - k0) * DT, DT))
      r["approach_down_cms"] = float(-100 * (tips[tc, e, 3, 2] - tips[k0, e, 3, 2]) / max((tc - k0) * DT, DT))
      r["d_g_cm"] = float(100 * d["d_g"][tc, e])
      # closure: commanded vs physical, relative to the open hand at t=0
      q0 = d["hand_q"][0, e]
      for lag in (0.1, 0.3):
        k = min(tc + int(round(lag / DT)), te - 1)
        cmd = np.linalg.norm(d["hand_tgt"][k, e] - q0)
        phy = np.linalg.norm(d["hand_q"][k, e] - q0)
        r[f"cmd_close_{lag}"] = float(cmd)
        r[f"phys_close_{lag}"] = float(phy)
        r[f"track_err_{lag}"] = float(np.linalg.norm(d["hand_tgt"][k, e] - d["hand_q"][k, e]))
      # object motion from contact to the lift (or 0.5 s after contact if never lifted)
      k1 = t_rise if t_rise >= 0 else min(tc + 25, te - 1)
      seg = slice(tc, max(k1, tc + 1))
      r["slide_cm"] = float(100 * np.linalg.norm(op[seg, e, :2] - op[tc, e, :2], axis=-1).max())
      r["tilt_c2l_deg"] = float(tl[seg, e].max())
      r["slide_pre_contact_cm"] = float(100 * np.linalg.norm(op[tc, e, :2] - op[0, e, :2]))
      # tipping mechanism: delay from first contact to 10 deg tilt, and its direction relative to the approach
      t10 = np.where(tl[tc:te, e] > 10.0)[0]
      r["t_tilt10_after_contact"] = float(t10[0] * DT) if len(t10) else None
      if len(t10):
        k = tc + int(t10[0])
        w_, x_, y_, z_ = oq[k, e]
        ax = np.array([2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_)])      # body z axis, horizontal part
        ap_ = op[tc, e, :2] - tips[tc, e, 3, :2]                                 # wrist -> object at contact
        r["tip_away_cos"] = float(ax @ ap_ / (np.linalg.norm(ax) * np.linalg.norm(ap_) + 1e-9))
        r["tilt10_before_lift"] = bool(t_rise < 0 or k < t_rise)
    rows.append(r)
  return rows


def outcome(d, key):
  return d[key].astype(bool) if key in d else None


def cross(dm, di, rm, ri):
  """Same env, both engines: divergence before contact (earliest contact of the two engines)."""
  out = []
  N = dm["alive"].shape[1]
  for e in range(N):
    tcs = [r["t_contact"] for r in (rm[e], ri[e]) if r["t_contact"] is not None]
    if not tcs:
      out.append(None)
      continue
    k = int(round(min(tcs) / DT))
    o = {"env": e, "k": k}
    for lab, kk in (("at_contact", k), ("minus0.5s", k - 25), ("t1s", min(50, k))):
      if kk < 0:  # not enough history before contact: no value (an earlier version substituted step 0)
        for q in ("wrist_cm", "est_cm", "obj_cm", "joint_rad"):
          o[f"{q}_{lab}"] = None
        continue
      o[f"wrist_cm_{lab}"] = float(100 * np.linalg.norm(dm["tips"][kk, e, 3] - di["tips"][kk, e, 3]))
      o[f"est_cm_{lab}"] = float(100 * np.linalg.norm(dm["obs"][kk, e, 50:53] - di["obs"][kk, e, 50:53]))
      o[f"obj_cm_{lab}"] = float(100 * np.linalg.norm(dm["obj_pos"][kk, e] - di["obj_pos"][kk, e]))
      o[f"joint_rad_{lab}"] = float(np.abs(dm["obs"][kk, e, :17] - di["obs"][kk, e, :17]).max())
    out.append(o)
  return out


def med(v):
  v = [x for x in v if x is not None]
  return (float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75)), len(v)) if v else None


def fmt(m, p=1):
  return "—" if m is None else f"{m[0]:.{p}f} [{m[1]:.{p}f}, {m[2]:.{p}f}] (n={m[3]})"


def summarize(rows, d):
  n = len(rows)
  s = {"n": n}
  for k in ("lifted", "tip_pre_lift", "floor", "contacted"):
    s[k] = int(sum(r[k] for r in rows))
  for k in ("success_ever", "kept"):
    o = outcome(d, k)
    s[k] = int(o.sum()) if o is not None else None
  tl10 = [r for r in rows if r.get("tilt10_before_lift")]
  s["tilt10_pre_lift"] = len(tl10)
  s["tilt10_dir"] = {"away": sum(r["tip_away_cos"] > 0.5 for r in tl10), "toward": sum(r["tip_away_cos"] < -0.5 for r in tl10),
                     "side": sum(abs(r["tip_away_cos"]) <= 0.5 for r in tl10)}
  fg = [r.get("first_group") for r in rows if r["contacted"]]
  s["first_group"] = {g: fg.count(g) for g in sorted(set(fg))}
  for k in ("t_contact", "pinch_h_frac", "thumb_h_frac", "fing_h_frac", "lat_off_cm", "approach_cms",
            "approach_down_cms", "d_g_cm", "cmd_close_0.1", "phys_close_0.1", "track_err_0.1", "cmd_close_0.3",
            "phys_close_0.3", "track_err_0.3", "slide_cm", "tilt_c2l_deg", "slide_pre_contact_cm",
            "t_tilt10_after_contact", "tip_away_cos"):
    s[k] = med([r.get(k) for r in rows])
    # split by lifted / not lifted
    s[k + "|lift"] = med([r.get(k) for r in rows if r["lifted"]])
    s[k + "|fail"] = med([r.get(k) for r in rows if not r["lifted"]])
  return s


def auc(x, y):
  x, y = np.asarray(x, float), np.asarray(y, bool)
  ok = ~np.isnan(x)
  x, y = x[ok], y[ok]
  if y.all() or (~y).all():
    return np.nan
  r = np.argsort(np.argsort(x)) + 1
  return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def post_lift(d, D, tag):
  """Lifted envs split into kept / success then lost / never succeeded: tilt in hand, final pose (plate = start pose)."""
  al, op, th = d["alive"], d["obj_pos"], d["table_h"]
  T, N = al.shape
  tl = tilt_deg(d["obj_quat"])
  te = al.sum(0)
  last, idx = np.clip(te - 1, 0, T - 1), np.arange(N)
  lifted = ((op[..., 2] - op[0, :, 2]) > RISE) & al
  L = lifted.any(0)
  tr = np.where(L, lifted.argmax(0), 0)
  tilt_r = np.where(L, tl[np.minimum(tr + 5, last), idx], np.nan)
  pl = np.load(D / f"mj_{tag}_init.npz")["init_plate_pos"]
  dpl = 100 * np.linalg.norm(op[last, idx, :2] - pl[:, :2], axis=-1)
  fz = 100 * (op[last, idx, 2] - th)
  se, kp = d["success_ever"].astype(bool), d["kept"].astype(bool)
  out = {}
  for lab, m in (("kept", L & kp), ("success_then_lost", L & se & ~kp), ("lifted_never_success", L & ~se)):
    out[lab] = {"n": int(m.sum())} if not m.any() else {
      "n": int(m.sum()), "tilt_in_hand_deg": float(np.nanmedian(tilt_r[m])), "tilt_in_hand_gt45": float((tilt_r[m] > 45).mean()),
      "final_tilt_gt60": float((tl[last, idx][m] > 60).mean()), "below_table": float((fz[m] < -1).mean()),
      "final_dist_plate_cm": float(np.median(dpl[m]))}
  return out


AUC_F = ("approach_cms", "approach_down_cms", "lat_off_cm", "d_g_cm", "pinch_h_frac", "thumb_h_frac", "fing_h_frac",
         "t_contact", "tilt_c2l_deg", "slide_cm")


def speed_table(runs, sdir, objs):
  """Exploratory: MuJoCo only, v17b, deploy arm speed scale 0.5 / 0.75 / 1.0 (trained range 0.5-1.0), 2 runs each."""
  L = ["## Arm speed check (MuJoCo, v17b, 2 × 128 envs per cell, same start states)", "",
       "| object | speed | lifted | kept | tip>30° before rise | tilt>10° before rise | wrist cm/s at contact | "
       "tilt 0.1 s after rise (lifted) |", "|---" * 8 + "|"]
  res = {}
  for g in objs:
    for sp, files in (("0.5", [sdir / f"mj_v17b_{g}_sp05_s1_{r}_trace.npz" for r in "ab"]),
                      ("0.75", [runs / f"mj_v17b_{g}_s1_trace.npz", runs / "rep" / f"mj_v17b_{g}_s1_trace.npz"]),
                      ("1.0", [sdir / f"mj_v17b_{g}_sp10_s1_{r}_trace.npz" for r in "ab"])):
      if not all(f.exists() for f in files):
        continue
      acc = {"lifted": 0, "kept": 0, "tip": 0, "t10": 0, "n": 0, "v": [], "tr": []}
      for f in files:
        d = load(f, "mj")
        rows = per_env(d)
        tl = tilt_deg(d["obj_quat"])
        acc["n"] += len(rows)
        acc["kept"] += int(d["kept"].sum())
        for r in rows:
          acc["lifted"] += r["lifted"]
          acc["tip"] += r["tip_pre_lift"]
          acc["t10"] += bool(r.get("tilt10_before_lift"))
          if r.get("approach_cms") is not None:
            acc["v"].append(r["approach_cms"])
          if r["t_rise"] is not None:
            k = min(int(round(r["t_rise"] / DT)) + 5, int(d["alive"][:, r["env"]].sum()) - 1)
            acc["tr"].append(float(tl[k, r["env"]]))
      res[(g, sp)] = acc
      L.append(f"| {g} | {sp} | {acc['lifted']}/{acc['n']} | {acc['kept']} | {acc['tip']} | {acc['t10']} | "
               f"{np.median(acc['v']):.0f} | {np.median(acc['tr']):.0f}° |")
  return L, {f"{g}@{sp}": {k: (v if not isinstance(v, list) else float(np.median(v))) for k, v in a.items()}
             for (g, sp), a in res.items()}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--dir", required=True)
  ap.add_argument("--tags", nargs="+", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--speed_dir", default=None, help="exploratory arm-speed runs (MuJoCo only)")
  a = ap.parse_args()
  D = Path(a.dir)
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  allres = {}
  lines = ["# Step 31B.2 · matched MuJoCo / Isaac grasp diagnostic", "",
           "Offline, sim state used for diagnosis only. Medians [IQR] (n). Heights are fractions of object height "
           "(0 = table, 1 = top) of link origins (thumb_2, mean of index_1/middle_1; pinch = their midpoint).", ""]
  for tag in a.tags:
    dm, di = load(D / f"mj_{tag}_trace.npz", "mj"), load(D / f"is_{tag}_trace.npz", "is")
    rm, ri = per_env(dm), per_env(di)
    sm, si = summarize(rm, dm), summarize(ri, di)
    cx = cross(dm, di, rm, ri)
    pair = {"both_lift": 0, "mj_only": 0, "is_only": 0, "neither": 0}
    for x, y in zip(rm, ri):
      pair[{(1, 1): "both_lift", (1, 0): "mj_only", (0, 1): "is_only", (0, 0): "neither"}[(x["lifted"], y["lifted"])]] += 1
    keys = next((list(o) for o in cx if o), [])
    cxs = {k: med([o[k] for o in cx if o]) for k in keys if k not in ("env", "k")}
    allres[tag] = {"mj": sm, "is": si, "pair_lift": pair, "cross": cxs, "rows_mj": rm, "rows_is": ri, "cross_rows": cx}
    lines += [f"## {tag}", "", "| | MuJoCo | Isaac |", "|---|---|---|"]
    for k in ("n", "contacted", "lifted", "success_ever", "kept", "tip_pre_lift", "floor", "first_group",
              "tilt10_pre_lift", "tilt10_dir"):
      lines.append(f"| {k} | {sm[k]} | {si[k]} |")
    for k, p in (("t_contact", 2), ("pinch_h_frac", 2), ("thumb_h_frac", 2), ("fing_h_frac", 2), ("lat_off_cm", 1),
                 ("approach_cms", 1), ("approach_down_cms", 1), ("d_g_cm", 1), ("cmd_close_0.1", 2),
                 ("phys_close_0.1", 2), ("track_err_0.1", 2), ("cmd_close_0.3", 2), ("phys_close_0.3", 2),
                 ("track_err_0.3", 2), ("slide_pre_contact_cm", 1), ("slide_cm", 1), ("tilt_c2l_deg", 1),
                 ("t_tilt10_after_contact", 2), ("tip_away_cos", 2)):
      lines.append(f"| {k} | {fmt(sm[k], p)} | {fmt(si[k], p)} |")
      lines.append(f"| ↳ lifted / not | {fmt(sm[k + '|lift'], p)} / {fmt(sm[k + '|fail'], p)} | "
                   f"{fmt(si[k + '|lift'], p)} / {fmt(si[k + '|fail'], p)} |")
    lines += ["", f"Same start, lift outcome per env: {pair}", "", "| cross-engine gap (same env) | median [IQR] |",
              "|---|---|"]
    for k, v in cxs.items():
      lines.append(f"| {k} | {fmt(v, 2)} |")
    reps = {}
    for eng, (d0, r0) in (("mj", (dm, rm)), ("is", (di, ri))):
      rep = D / "rep" / f"{eng}_{tag}_trace.npz"
      if not rep.exists():  # same engine, same start: run-to-run noise floor (neither engine is bitwise repeatable)
        continue
      dr = load(rep, eng)
      rr = per_env(dr)
      cr = cross(d0, dr, r0, rr)
      prr = {"both_lift": 0, "a_only": 0, "b_only": 0, "neither": 0}
      for x, y in zip(r0, rr):
        prr[{(1, 1): "both_lift", (1, 0): "a_only", (0, 1): "b_only", (0, 0): "neither"}[(x["lifted"], y["lifted"])]] += 1
      reps[eng] = {"pair_lift": prr, "cross": {k: med([o[k] for o in cr if o]) for k in keys if k not in ("env", "k")},
                   "summary": summarize(rr, dr), "lifted": int(sum(r["lifted"] for r in rr))}
      lines += ["", f"{eng} replicate (same start, same engine): lift per env {prr}; lifted {reps[eng]['lifted']}"]
    if reps:
      allres[tag]["replicate"] = reps
      lines += ["", "| gap (same env) | " + " | ".join(f"{e} vs {e}" for e in reps) + " | mj vs is |",
                "|---" * (len(reps) + 2) + "|"]
      for k in cxs:
        lines.append(f"| {k} | " + " | ".join(fmt(reps[e]["cross"][k], 2) for e in reps) + f" | {fmt(cxs[k], 2)} |")
    lines.append("")
  # post-lift breakdown and within-case associations with "kept" (contacted envs)
  pl_lines = ["## After the lift: where lifted objects are lost", "",
              "Tilt in hand = 0.1 s after the 3 cm rise. Final pose at the last valid step; plate = its start position.", "",
              "| case | engine | group | n | tilt in hand (median) | >45° in hand | final tilt >60° | below table | "
              "final dist to plate cm |", "|---" * 9 + "|"]
  aucs = {"mj": {f: [] for f in AUC_F}, "is": {f: [] for f in AUC_F}}
  for tag in a.tags:
    for eng in ("mj", "is"):
      d = load(D / f"{eng}_{tag}_trace.npz", eng)
      pb = post_lift(d, D, tag)
      allres[tag].setdefault("post_lift", {})[eng] = pb
      for lab, v in pb.items():
        if v["n"]:
          pl_lines.append(f"| {tag} | {eng} | {lab} | {v['n']} | {v['tilt_in_hand_deg']:.0f}° | {v['tilt_in_hand_gt45']:.2f} | "
                          f"{v['final_tilt_gt60']:.2f} | {v['below_table']:.2f} | {v['final_dist_plate_cm']:.1f} |")
      rows = [r for r in allres[tag]["rows_" + eng] if r["contacted"]]
      kept = np.array([bool(d["kept"][r["env"]]) for r in rows])
      for f in AUC_F:
        v = auc([r[f] if r.get(f) is not None else np.nan for r in rows], kept)
        if not np.isnan(v):
          aucs[eng][f].append(float(v))
  au_lines = ["## Which contact variables go with 'kept'? (within case, contacted envs)", "",
              "AUC of each variable for kept vs not, per case; median [min, max] over the cases. 0.5 = no association; "
              "< 0.5 = smaller values go with kept.", "", "| variable | MuJoCo | Isaac |", "|---|---|---|"]
  for f in AUC_F:
    au_lines.append(f"| {f} | " + " | ".join(
      f"{np.median(aucs[e][f]):.2f} [{min(aucs[e][f]):.2f}, {max(aucs[e][f]):.2f}]" for e in ("mj", "is")) + " |")
  lines += [""] + pl_lines + [""] + au_lines + [""]
  # overview: one row per case
  ov = ["## Overview", "", "Counts out of n per engine (MuJoCo / Isaac). agree = same lift outcome per env (same start).", "",
        "| case | n | lifted | kept | tip>30° before rise | tilt>10° before rise | t contact→10° s | pinch h/H | "
        "wrist cm/s | agree mj-mj | agree is-is | agree mj-is |", "|---" * 12 + "|"]
  for tag, r in allres.items():
    m, i = r["mj"], r["is"]
    rp = r.get("replicate", {})
    ag = lambda pl: f"{pl['both_lift'] + pl['neither']}/{sum(pl.values())}"
    f2 = lambda x: "—" if x is None else f"{x[0]:.2f}"
    ov.append(f"| {tag} | {m['n']} | {m['lifted']} / {i['lifted']} | {m['kept']} / {i['kept']} | "
              f"{m['tip_pre_lift']} / {i['tip_pre_lift']} | {m['tilt10_pre_lift']} / {i['tilt10_pre_lift']} | "
              f"{f2(m['t_tilt10_after_contact'])} / {f2(i['t_tilt10_after_contact'])} | "
              f"{f2(m['pinch_h_frac'])} / {f2(i['pinch_h_frac'])} | "
              f"{m['approach_cms'][0]:.0f} / {i['approach_cms'][0]:.0f} | "
              f"{ag(rp['mj']['pair_lift']) if 'mj' in rp else '—'} | {ag(rp['is']['pair_lift']) if 'is' in rp else '—'} | "
              f"{ag(r['pair_lift'])} |")
  lines = lines[:4] + ov + [""] + lines[4:]
  if a.speed_dir:
    sl, sres = speed_table(D, Path(a.speed_dir), ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"])
    lines = lines[:4] + ov + [""] + sl + [""] + lines[4 + len(ov) + 1:]
    (out / "speed.json").write_text(json.dumps(sres, indent=1))
  (out / "report.md").write_text("\n".join(lines))
  (out / "summary.json").write_text(json.dumps({t: {k: v for k, v in r.items() if not k.endswith("rows")}
                                                for t, r in allres.items()}, indent=1))
  (out / "rows.json").write_text(json.dumps(allres, indent=0))
  print("\n".join(lines))


if __name__ == "__main__":
  main()
