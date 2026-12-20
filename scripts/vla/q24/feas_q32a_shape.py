"""Step 32A part 2 (offline, CPU): can the robot's own RGB-D shape features + proprioception tell that a grasp is
going bad before the object rises, on fresh layouts, in the other physics engine and for another policy?

Data: output/vla/q32a/runs ({mj,is}_<pol>_<obj>[_lying]_s<seed>_trace.npz, recorded with --shape / --trace): per camera
frame the shape features of q32_shape.py (robot's colour mask + depth + waist encoders), plus the usual trace.

HARD RULE separation:
- FEATURES: robot-available only. Shape features of the latest frame DELIVERED by the decision step (capture + 2 steps
  latency), a robot-known baseline (frames 0.6-0.1 s before t_close), proprioception (encoders, joint velocities, own
  hand command, FK grasp site, IMU) and the delivered object estimate. t_close is robot-known (feas_q32a.py).
- LABELS (not kept, sideways at the rise, toppled before the rise) and the rise time use simulator state OFFLINE ONLY.
- Probes are small logistic models on CPU, diagnostics only; nothing here drives a controller.

Usage: .venv/bin/python -B scripts/vla/q24/feas_q32a_shape.py [--out output/vla/q32a/report]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import analyze_q31b2 as A  # noqa: E402
import q32_shape as QS  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--runs", default=str(ROOT / "output/vla/q32a/runs"))
ap.add_argument("--out", default=str(ROOT / "output/vla/q32a/report"))
ap.add_argument("--fa", type=float, default=0.10)
ap.add_argument("--lat", type=int, default=2, help="camera delivery latency [steps]")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
DT = 0.02
DELAYS = [0.1, 0.2, 0.3, 0.4, 0.6]
SIDE, TOPPLE = 60.0, 45.0

from g1pp import safety as SF  # noqa: E402

spec = json.load(open(ROOT / "output/deploy/v17b5400/deploy_spec.json"))
OBS_J = spec["observation"]["obs_joint_names"]
DEF = torch.tensor([spec["joints"][n]["default_pos"] for n in OBS_J], dtype=torch.float32)
FK = SF.ChainFK(SF.Chain.load(str(ROOT / "output/vla/q30/right_grasp_chain.json")), OBS_J, "cpu")
G_OPEN, G_CLOSED = np.array(spec["action"]["grasp_open"]), np.array(spec["action"]["grasp_closed"])
TO_OBS = [0, 1, 2, 5, 6, 3, 4]
SH = {n: i for i, n in enumerate(QS.NAMES)}


def delivered_index(cap, offset, lat):
  """For each step k: index of the latest captured frame the robot has received by step k (-1 if none).
  MuJoCo frames (offset 0) are captured at the end of step t; Isaac frames (offset -1) at the start of step s."""
  T = len(cap)
  out = np.full(T, -1)
  last = -1
  avail = {}
  for t in np.nonzero(cap)[0]:
    avail.setdefault(int(t) + lat + (1 if offset == 0 else 0), []).append(int(t))
  for k in range(T):
    for t in avail.get(k, []):
      last = max(last, t)
    out[k] = last
  return out


def one_file(path, eng):
  name = Path(path).name.replace("_trace.npz", "")
  _, pol, obj, *rest = name.split("_")
  lying = "lying" in rest
  seed = int([r for r in rest if r.startswith("s")][-1][1:])
  d = A.load(Path(path), eng)
  al, obs = d["alive"], d["obs"]
  T, N = al.shape
  te = al.sum(0)
  tl = A.tilt_deg(d["obj_quat"])
  dz = d["obj_pos"][..., 2] - d["obj_pos"][0, :, 2]
  site = FK(torch.from_numpy(obs[..., :17].reshape(-1, 17)) + DEF)["site"].numpy().reshape(T, N, 3)
  est, valid = obs[..., 50:53], obs[..., 53] > 0.5
  den = np.where(np.abs(G_CLOSED - G_OPEN) > 1e-6, G_CLOSED - G_OPEN, 1.0)
  close = ((d["hand_tgt"] - G_OPEN) / den).mean(-1)
  hand_pos = obs[..., 10:17] + DEF[10:17].numpy()
  tgt_obs = d["hand_tgt"][..., TO_OBS]
  shp = d["shape"]
  di = delivered_index(d["shape_cap"], int(d["shape_state_offset"]), args.lat)
  rows = []
  for e in range(N):
    n = int(te[e])
    if n < 40:
      continue
    rise = np.nonzero(dz[:n, e] > 0.03)[0]
    t_rise = int(rise[0]) if len(rise) else -1
    pre = slice(0, t_rise if t_rise >= 0 else n)
    dc = np.diff(close[:n, e], prepend=close[0, e])
    cand = valid[:n, e] & (close[:n, e] > 0.10) & (dc > 0) & (np.linalg.norm(site[:n, e] - est[:n, e], axis=-1) < 0.10)
    t_close = int(np.argmax(cand)) if cand.any() else -1
    r = dict(eng=eng, pol=pol, obj=obj, lying=lying, seed=seed, env=e, kept=bool(d["kept"][e]), t_rise=t_rise,
             t_close=t_close, lifted=t_rise >= 0, side_at_rise=bool(t_rise >= 0 and tl[t_rise, e] > SIDE),
             topple=bool((tl[pre, e] > TOPPLE).any()), file=name)
    if t_close >= 0:
      # robot-known baseline: delivered frames between 0.6 s and 0.1 s before t_close
      b_idx = sorted({int(di[k]) for k in range(max(t_close - 30, 0), max(t_close - 5, 1)) if di[k] >= 0})
      base = np.array([shp[i, e] for i in b_idx]) if b_idx else np.full((1, QS.F), np.nan)
      b = np.nanmedian(base, 0) if np.isfinite(base[:, 1]).any() else np.full(QS.F, np.nan)
      r["base_ok"] = bool(np.isfinite(b[1]))
      for dl in DELAYS:
        k = t_close + int(round(dl / DT))
        if k >= n:
          continue
        # last 3 delivered frames up to k (robustness to single occluded frames)
        idx = sorted({int(di[j]) for j in range(max(k - 6, 0), k + 1) if di[j] >= 0})[-3:]
        cur = np.array([shp[i, e] for i in idx]) if idx else np.full((1, QS.F), np.nan)
        fin = np.isfinite(cur[:, 1])
        c = np.nanmedian(cur[fin], 0) if fin.any() else np.full(QS.F, np.nan)
        ext_b, ext_c = b[SH["z95"]] - b[SH["z05"]], c[SH["z95"]] - c[SH["z05"]]
        f_s = [float(fin.any()), c[SH["n"]] / max(b[SH["n"]], 1.0) if np.isfinite(b[SH["n"]]) else 0.0,
               c[SH["elev"]], c[SH["elev"]] - b[SH["elev"]], ext_c, ext_c - ext_b, ext_c / ext_b if ext_b > 0 else np.nan,
               c[SH["z95"]] - b[SH["z95"]], c[SH["s_z"]] - b[SH["s_z"]], c[SH["s_maj"]] - b[SH["s_maj"]],
               c[SH["s_min"]] - b[SH["s_min"]], *(c[1:4] - b[1:4])]
        k5 = max(k - 5, 0)
        f_p = [*hand_pos[k, e], *obs[k, e, 27:34], *(tgt_obs[k, e] - hand_pos[k, e]), close[k, e],
               *(site[k, e] - site[t_close, e]), *((site[k, e] - site[k5, e]) / (5 * DT)), *obs[k, e, 34:40],
               float(valid[k, e]), obs[k, e, 54], *((est[k, e] - est[t_close, e]) * valid[k, e])]
        r[f"S@{dl}"] = [float(x) for x in f_s]
        r[f"P@{dl}"] = [float(x) for x in f_p]
        r[f"pre@{dl}"] = bool(t_rise < 0 or k < t_rise)
        r[f"tilt@{dl}"] = float(tl[k, e])  # label side only (offline): object tilt at the decision instant
    rows.append(r)
  return rows


def fit(X, y, lam=3.0):
  mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
  Z = np.nan_to_num((X - mu) / sd)
  Z = np.column_stack([np.ones(len(Z)), Z])
  w = np.zeros(Z.shape[1])
  for _ in range(60):
    p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
    g = Z.T @ (p - y) + lam * np.r_[0, w[1:]]
    H = (Z * (p * (1 - p))[:, None]).T @ Z + lam * np.diag(np.r_[0, np.ones(len(w) - 1)])
    w -= np.linalg.solve(H, g)
  return lambda Xn: 1 / (1 + np.exp(-np.clip(np.column_stack([np.ones(len(Xn)), np.nan_to_num((Xn - mu) / sd)]) @ w,
                                             -30, 30)))


def auc(s, y):
  y = np.asarray(y, bool)
  if y.all() or (~y).all():
    return float("nan")
  r = np.argsort(np.argsort(s)) + 1
  return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def X(rows, fs, dl):
  return np.array([(r[f"S@{dl}"] if "S" in fs else []) + (r[f"P@{dl}"] if "P" in fs else []) for r in rows], float)


def run_probe(train, test, fs, dl, lab):
  f = fit(X(train, fs, dl), np.array([lab(r) for r in train], float))
  s_tr, s_te = f(X(train, fs, dl)), f(X(test, fs, dl))
  ok_tr = np.array([r["kept"] for r in train])
  thr = np.quantile(s_tr[ok_tr], 1 - args.fa)
  y = np.array([lab(r) for r in test], bool)
  kept = np.array([r["kept"] for r in test])
  fl = s_te > thr
  lead = [(r["t_rise"] - r["t_close"] - round(dl / DT)) * DT for r, a_, b_ in zip(test, fl, y) if a_ and b_ and r["t_rise"] >= 0]
  return dict(n=len(test), pos=int(y.sum()), auc=auc(s_te, y), caught=int((fl & y).sum()), fa=int((fl & kept).sum()),
              kept=int(kept.sum()), lead=float(np.median(lead)) if lead else float("nan"))


def main():
  rows = []
  for eng in ("mj", "is"):
    for p in sorted(Path(args.runs).glob(f"{eng}_*_trace.npz")):
      rows += one_file(p, eng)
  json.dump(rows, open(OUT / "rows.json", "w"), default=float)
  L = ["# Step 32A · Can the robot see a grasp going bad before the lift? (offline observability study)", "",
       "Features: robot-available only (own RGB-D mask shape features, delivered with 2-step latency; encoders, own hand "
       "command, FK grasp site, IMU, delivered estimate). Labels: simulator state, offline only. Decision at "
       "t_close + delay; only decisions before the object's 3 cm rise count.", ""]
  # A. world facts (labels only)
  L += ["## A. Outcomes per run (v17b unless named)", "", "| run | n | kept | lifted | toppled before rise | "
        "sideways at rise | kept among toppled |", "|---|---|---|---|---|---|---|"]
  for f in sorted({r["file"] + "|" + r["eng"] for r in rows}):
    fn, eng = f.split("|")
    rr = [r for r in rows if r["file"] == fn and r["eng"] == eng]
    tp = [r for r in rr if r["topple"]]
    L.append(f"| {eng} {fn[3:]} | {len(rr)} | {sum(r['kept'] for r in rr)} | {sum(r['lifted'] for r in rr)} | {len(tp)} | "
             f"{sum(r['side_at_rise'] for r in rr)} | {sum(r['kept'] for r in tp)}/{len(tp)} |")
  # B. raw separability of single shape features at each delay (upright starts, cylinders, v17b, seed 1+2)
  L += ["", "## B. Single shape features: toppled-before-rise vs not (AUC; upright starts, v17b, cylinders)", "",
        "| engine | delay s | n | toppled | frame delivered | elev | Δelev | z extent ratio | Δz95 | n px ratio |",
        "|---|---|---|---|---|---|---|---|---|---|"]
  for eng in ("mj", "is"):
    for dl in DELAYS:
      rr = [r for r in rows if r["eng"] == eng and r["pol"] == "v17b" and not r["lying"] and r["obj"].startswith("cyl")
            and f"S@{dl}" in r and r[f"pre@{dl}"]]
      if not rr:
        continue
      y = np.array([r["topple"] for r in rr])
      S = np.array([r[f"S@{dl}"] for r in rr], float)
      cols = {"elev": 2, "Δelev": 3, "ratio": 6, "Δz95": 7, "npx": 1}
      a = {k: auc(np.nan_to_num(S[:, i] * (-1 if k in ("ratio", "Δz95") else 1), nan=0.0), y) for k, i in cols.items()}
      L.append(f"| {eng} | {dl} | {len(rr)} | {int(y.sum())} | {np.mean(S[:, 0]):.2f} | {a['elev']:.2f} | {a['Δelev']:.2f} | "
               f"{a['ratio']:.2f} | {a['Δz95']:.2f} | {a['npx']:.2f} |")
  # B2. pure observability: is the object ALREADY tilted > 45 deg at the decision instant (sim label), and does the
  # delivered shape show it? (cylinders and blocks, upright starts, v17b)
  L += ["", "## B2. Observability of the current state: tilt > 45° now vs not (AUC of single shape features)", "",
        "| engine | delay s | n | tilted now | elev | Δelev | z extent ratio (inv) | Δz95 (inv) |", "|---|---|---|---|---|---|---|---|"]
  for eng in ("mj", "is"):
    for dl in DELAYS:
      rr = [r for r in rows if r["eng"] == eng and r["pol"] == "v17b" and not r["lying"] and f"S@{dl}" in r
            and r[f"pre@{dl}"]]
      if not rr:
        continue
      y = np.array([r[f"tilt@{dl}"] > TOPPLE for r in rr])
      S = np.nan_to_num(np.array([r[f"S@{dl}"] for r in rr], float), nan=0.0)
      L.append(f"| {eng} | {dl} | {len(rr)} | {int(y.sum())} | {auc(S[:, 2], y):.2f} | {auc(S[:, 3], y):.2f} | "
               f"{auc(-S[:, 6], y):.2f} | {auc(-S[:, 7], y):.2f} |")
  # C. probes
  labels = {"toppled before rise": lambda r: r["topple"], "not kept": lambda r: not r["kept"]}
  splits = {
    "mj s1 → mj s2 (fresh layouts)": (("mj", "v17b", 1), ("mj", "v17b", 2)),
    "is s1 → is s2 (fresh layouts)": (("is", "v17b", 1), ("is", "v17b", 2)),
    "mj s1 → is s2 (engine + layouts)": (("mj", "v17b", 1), ("is", "v17b", 2)),
    "is s1 → mj s2 (engine + layouts)": (("is", "v17b", 1), ("mj", "v17b", 2)),
    "mj s1 → mj V19c s2 (policy)": (("mj", "v17b", 1), ("mj", "v19c", 2)),
    "is s1 → is V19c s2 (policy)": (("is", "v17b", 1), ("is", "v19c", 2)),
  }
  res = {}
  for lab_name, lab in labels.items():
    L += ["", f"## C. Probe, label = {lab_name} (all upright objects incl. blocks; threshold at {int(100 * args.fa)}% "
          "false alarms on kept grasps of the training set)", "",
          "| split | features | delay s | n | positives | AUC | caught | FA kept / kept | lead to rise s |",
          "|---|---|---|---|---|---|---|---|---|"]
    for sname, (trk, tek) in splits.items():
      for dl in (0.1, 0.2, 0.3, 0.4):
        for fs in ("P", "S", "PS"):
          sel = lambda k: [r for r in rows if (r["eng"], r["pol"], r["seed"]) == k and not r["lying"] and f"S@{dl}" in r
                           and r[f"pre@{dl}"]]
          tr, te_ = sel(trk), sel(tek)
          if not tr or not te_:
            continue
          o = run_probe(tr, te_, fs, dl, lab)
          res[f"{lab_name}|{sname}|{fs}|{dl}"] = o
          L.append(f"| {sname} | {fs} | {dl} | {o['n']} | {o['pos']} | {o['auc']:.2f} | {o['caught']} | "
                   f"{o['fa']}/{o['kept']} | {o['lead']:.2f} |")
  (OUT / "report.md").write_text("\n".join(L))
  (OUT / "summary.json").write_text(json.dumps(res, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
