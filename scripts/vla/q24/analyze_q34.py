"""Step 34B (offline, CPU): does removing MuJoCo-only evaluation differences shrink the cross-engine disagreement?

Groups (frozen v17b 5400, 128 matched starts, layout seed 1, 10 same-start runs each):
  mj_b0   MuJoCo as in Step 33 (finger offset on, emulated balance feedback on, 5 cm cube inertia)
  mj_b5   MuJoCo with --no_finger_offset --plain_hold --obj_inertia        (output/vla/q34/b)
  mj_foff MuJoCo b5 but the +-0.05 rad finger offsets re-drawn per run      (robustness: calibration vs layout)
  is      Isaac (no finger offset, legs at default targets, own inertia)
Outcomes: topple (tilt > 45 deg before the first 3 cm rise, live horizon), kept (native), stable (31B.3 common stable
finish, 4 cm). All labels are simulator state used OFFLINE only; nothing here feeds a controller.

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q34.py [--out output/vla/q34/report] [--boot 2000]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze_q31b2 as A  # noqa: E402
import analyze_q31b3 as B  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "output/vla/q34/report"))
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
R31, R32, R33, R34 = (ROOT / p for p in ("output/vla/q31b2/runs", "output/vla/q32a/reps", "output/vla/q33/reps",
                                         "output/vla/q34/b"))
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
OUTC = ("topple", "kept", "stable")
TOPPLE = 45.0
RNG = np.random.default_rng(3401)


def files(group, obj):
  if group == "mj_b0":
    f = [R31 / f"mj_v17b_{obj}_s1_trace.npz", R31 / f"rep/mj_v17b_{obj}_s1_trace.npz"]
    f += [R32 / f"mj_v17b_{obj}_s1_r{r}_trace.npz" for r in range(1, 9)]
  elif group == "is":
    f = [R31 / f"is_v17b_{obj}_s1_trace.npz", R31 / f"rep/is_v17b_{obj}_s1_trace.npz"]
    f += [R33 / f"is_v17b_{obj}_s1_r{r}_trace.npz" for r in range(1, 9)]
  else:
    c = group.split("_")[1]
    f = [R34 / f"mj_{c}_v17b_{obj}_s1_r{r}_trace.npz" for r in range(1, 11)]
  return [p for p in f if p.exists()]


def outcomes(path, eng, plate_xy):
  d = A.load(path, eng)  # drops the MuJoCo terminal (next-spawn) sample from alive
  al = d["alive"]
  te = al.sum(0)
  tl = A.tilt_deg(d["obj_quat"])
  dz = d["obj_pos"][..., 2] - d["obj_pos"][0, :, 2]
  N = al.shape[1]
  top = np.zeros(N, bool)
  for e in range(N):
    n = int(te[e])
    rise = np.nonzero(dz[:n, e] > A.RISE)[0]
    top[e] = bool((tl[: (int(rise[0]) if len(rise) else n), e] > TOPPLE).any())
  raw = B.read_trace(path)
  st = B.score(raw, eng, plate_xy)["stable"]
  return dict(topple=top, kept=d["kept"].astype(bool), stable=st.astype(bool)), d


def disagree_terms(P, Q, RP, RQ):
  """Per-layout: within-run-pair disagreement of each group and cross-group disagreement (all run pairings)."""
  wp = 2 * P * (1 - P) * RP / (RP - 1)
  wq = 2 * Q * (1 - Q) * RQ / (RQ - 1)
  cr = P + Q - 2 * P * Q
  return wp, wq, cr


def excess_ci(P, Q, RP, RQ, boot):
  wp, wq, cr = disagree_terms(P, Q, RP, RQ)
  ex = cr - (wp + wq) / 2
  n = len(P)
  bs = np.array([ex[RNG.integers(0, n, n)].mean() for _ in range(boot)])
  return dict(within_a=float(wp.mean()), within_b=float(wq.mean()), cross=float(cr.mean()), excess=float(ex.mean()),
              lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5))), ex


def loo_auc(Y):
  R_ = Y.shape[0]
  s, y = [], []
  for r in range(R_):
    s.append((Y.sum(0) - Y[r]) / (R_ - 1))
    y.append(Y[r])
  return A_auc(np.concatenate(s), np.concatenate(y))


def A_auc(s, y):
  y = np.asarray(y, bool)
  if y.all() or (~y).all():
    return float("nan")
  _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
  r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.0
  r = (np.bincount(inv, weights=r) / cnt)[inv]
  return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def early_gap(dm, di):
  """Median wrist distance (mm) MuJoCo vs Isaac run at fixed ticks (same index convention as 31B.3 gaps)."""
  out = {}
  for k in (0, 4, 9, 24):
    ok = dm["alive"][k] & di["alive"][k]
    out[f"tick{k + 1}"] = float(np.median(np.linalg.norm(dm["tips"][k][ok, 3] - di["tips"][k][ok, 3], axis=-1)) * 1000)
  return out


def main():
  S = {"groups": {}, "excess": {}, "loo_auc": {}, "early_wrist_mm": {}, "files": {}}
  L = ["# Step 34B: removing MuJoCo-only evaluation differences", "",
       "Frozen v17b 5400, 128 matched starts (layout seed 1), 10 same-start runs per group. Labels are offline "
       "simulator state only. Excess = cross-group run-pair disagreement minus the mean within-group run-pair "
       "disagreement, in percentage points, with a 95% bootstrap over layouts (all runs of a layout kept together).", ""]
  Y, first = {}, {}
  for obj in OBJS:
    plate_xy = np.load(R31 / f"mj_v17b_{obj}_s1_init.npz")["init_plate_pos"][:, :2]
    for g in ("mj_b0", "mj_b5", "mj_foff", "is"):
      fs = files(g, obj)
      if len(fs) < 2:
        continue
      S["files"][f"{g}/{obj}"] = [str(f.relative_to(ROOT)) for f in fs]
      rows = {k: [] for k in OUTC}
      for i_, f in enumerate(fs):
        o, d = outcomes(f, "is" if g == "is" else "mj", plate_xy)
        for k in OUTC:
          rows[k].append(o[k])
        if i_ == 0:
          first[(g, obj)] = d
      Y[(g, obj)] = {k: np.stack(v).astype(float) for k, v in rows.items()}
  for k in OUTC:
    L += [f"## {k}", "", "| object | group | runs | rate % | within % | LOO AUC | vs Isaac: within Isaac % | cross % | "
          "excess pp [95%] | vs mj_b0: cross % | excess pp [95%] |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for obj in OBJS:
      for g in ("mj_b0", "mj_b5", "mj_foff", "is"):
        if (g, obj) not in Y:
          continue
        Yg = Y[(g, obj)][k]
        R_ = Yg.shape[0]
        P = Yg.mean(0)
        w = float((2 * P * (1 - P) * R_ / (R_ - 1)).mean())
        au = loo_auc(Yg)
        S["groups"][f"{k}/{obj}/{g}"] = dict(runs=R_, rate=float(P.mean()), within=w, loo_auc=au)
        cells = [obj, g, str(R_), f"{100 * P.mean():.1f}", f"{100 * w:.1f}", f"{au:.3f}"]
        for ref in ("is", "mj_b0"):
          if g == ref or (ref, obj) not in Y:
            cells += ["", "", ""] if ref == "is" else ["", ""]
            continue
          Yr = Y[(ref, obj)][k]
          e, _ = excess_ci(P, Yr.mean(0), R_, Yr.shape[0], args.boot)
          S["excess"][f"{k}/{obj}/{g}_vs_{ref}"] = e
          if ref == "is":
            cells += [f"{100 * e['within_b']:.1f}", f"{100 * e['cross']:.1f}",
                      f"{100 * e['excess']:+.1f} [{100 * e['lo']:+.1f}, {100 * e['hi']:+.1f}]"]
          else:
            cells += [f"{100 * e['cross']:.1f}", f"{100 * e['excess']:+.1f} [{100 * e['lo']:+.1f}, {100 * e['hi']:+.1f}]"]
        L.append("| " + " | ".join(cells) + " |")
    # paired change in excess vs Isaac: b5 minus b0
    L += ["", f"Change in excess vs Isaac, mj_b5 minus mj_b0 ({k}, paired layout bootstrap):", ""]
    for obj in OBJS:
      if not all((g, obj) in Y for g in ("mj_b0", "mj_b5", "is")):
        continue
      Q = Y[("is", obj)][k]
      _, e0 = excess_ci(Y[("mj_b0", obj)][k].mean(0), Q.mean(0), Y[("mj_b0", obj)][k].shape[0], Q.shape[0], 10)
      _, e5 = excess_ci(Y[("mj_b5", obj)][k].mean(0), Q.mean(0), Y[("mj_b5", obj)][k].shape[0], Q.shape[0], 10)
      dlt = e5 - e0
      n = len(dlt)
      bs = np.array([dlt[RNG.integers(0, n, n)].mean() for _ in range(args.boot)])
      S["excess"][f"{k}/{obj}/delta_b5_minus_b0"] = dict(delta=float(dlt.mean()), lo=float(np.percentile(bs, 2.5)),
                                                         hi=float(np.percentile(bs, 97.5)))
      L.append(f"- {obj}: {100 * dlt.mean():+.1f} pp [{100 * np.percentile(bs, 2.5):+.1f}, "
               f"{100 * np.percentile(bs, 97.5):+.1f}]")
    L.append("")
  L += ["## Early wrist distance to the first Isaac run (median mm, before contact matters)", "",
        "| object | group | tick1 | tick5 | tick10 | tick25 |", "|---|---|---|---|---|---|"]
  for obj in OBJS:
    if ("is", obj) not in first:
      continue
    for g in ("mj_b0", "mj_b5", "mj_foff"):
      if (g, obj) in first:
        eg = early_gap(first[(g, obj)], first[("is", obj)])
        S["early_wrist_mm"][f"{obj}/{g}"] = eg
        L.append(f"| {obj} | {g} | " + " | ".join(f"{v:.1f}" for v in eg.values()) + " |")
  (OUT / "report.md").write_text("\n".join(L) + "\n")
  (OUT / "summary.json").write_text(json.dumps(S, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
