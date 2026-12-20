"""Step 32A part 1 (offline, CPU, read-only): can the robot tell, BEFORE the object rises, that a grasp is going bad?

Data: the Step 31B.2 traces (output/vla/q31b2/runs): v17b and V19c, 6 objects x 128 starts, MuJoCo (2 runs) and
Isaac (v17b 2 runs, V19c 1). Nothing is simulated or trained here except small logistic probes on CPU.

Separation of information (HARD RULE):
- FEATURES use only what the robot has: the actor observation (encoders, joint velocities, IMU, own last action,
  camera object estimate with validity and age), its own hand command (targets it sent) and encoder FK of the grasp
  site (MJCF chain). The decision instant is robot-known: t_close = first step with a valid estimate, the commanded
  hand closure rising past 10% and the FK grasp site within 10 cm of the estimate; decisions at t_close + delta.
- LABELS and TIMELINES (object tilt, 3 cm rise, kept) use simulator state OFFLINE ONLY. The probes are diagnostics,
  never a controller.

Usage: .venv/bin/python -B scripts/vla/q24/feas_q32a.py [--out output/vla/q32a/offline]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import analyze_q31b2 as A  # same folder: load() drops the MuJoCo post-reset step, tilt_deg()

ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--runs", default=str(ROOT / "output/vla/q31b2/runs"))
ap.add_argument("--out", default=str(ROOT / "output/vla/q32a/offline"))
ap.add_argument("--deltas", default="0,0.2,0.4,0.6,0.8")
ap.add_argument("--fa", type=float, default=0.10, help="false-alarm budget on kept grasps (threshold from training)")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
DT = 0.02
DELTAS = [float(x) for x in args.deltas.split(",")]
OBJS = ["cyl46x70", "cyl46x58", "cyl54x70", "cyl54x58", "box46x46x70", "box54x54x58"]
SIDE = 60.0  # deg: axis within 30 deg of horizontal

from g1pp import safety as SF  # noqa: E402

spec = json.load(open(ROOT / "output/deploy/v17b5400/deploy_spec.json"))
OBS_J = spec["observation"]["obs_joint_names"]
DEF = torch.tensor([spec["joints"][n]["default_pos"] for n in OBS_J], dtype=torch.float32)
FK = SF.ChainFK(SF.Chain.load(str(ROOT / "output/vla/q30/right_grasp_chain.json")), OBS_J, "cpu")
G_OPEN = np.array(spec["action"]["grasp_open"])
G_CLOSED = np.array(spec["action"]["grasp_closed"])
# hand_tgt / hand_q order = grasp_joint_names (thumb0,1,2, index0,1, middle0,1); obs order thumb0,1,2, middle0,1, index0,1
TO_OBS = [0, 1, 2, 5, 6, 3, 4]


def one_file(path, eng, pol, obj, run):
  d = A.load(Path(path), eng)
  al, obs = d["alive"], d["obs"]
  T, N = al.shape
  te = al.sum(0)
  tl = A.tilt_deg(d["obj_quat"])
  dz = d["obj_pos"][..., 2] - d["obj_pos"][0, :, 2]
  site = FK(torch.from_numpy(obs[..., :17].reshape(-1, 17)) + DEF)["site"].numpy().reshape(T, N, 3)
  est, valid = obs[..., 50:53], obs[..., 53] > 0.5
  den = np.where(np.abs(G_CLOSED - G_OPEN) > 1e-6, G_CLOSED - G_OPEN, 1.0)
  close = ((d["hand_tgt"] - G_OPEN) / den).mean(-1)  # own command, 0 = open, 1 = closed
  tgt_obs = d["hand_tgt"][..., TO_OBS]
  hand_pos = obs[..., 10:17] + DEF[10:17].numpy()  # encoder (absolute)
  rows = []
  for e in range(N):
    n = int(te[e])
    if n < 30:
      continue
    rise = np.nonzero(dz[:n, e] > 0.03)[0]
    t_rise = int(rise[0]) if len(rise) else -1
    side = np.nonzero(tl[:n, e] > SIDE)[0]
    t_side = int(side[0]) if len(side) else -1
    dc = np.diff(close[:n, e], prepend=close[0, e])
    cand = valid[:n, e] & (close[:n, e] > 0.10) & (dc > 0) & (np.linalg.norm(site[:n, e] - est[:n, e], axis=-1) < 0.10)
    t_close = int(np.argmax(cand)) if cand.any() else -1
    r = dict(eng=eng, pol=pol, obj=obj, run=run, env=e, kept=bool(d["kept"][e]), t_rise=t_rise, t_side=t_side,
             t_close=t_close, side_at_rise=bool(t_rise >= 0 and tl[t_rise, e] > SIDE), lifted=t_rise >= 0, n=n)
    if t_close >= 0:
      k0 = t_close
      e0 = est[k0, e]
      s0 = site[k0, e]
      for dl in DELTAS:
        k = k0 + int(round(dl / DT))
        if k >= n:
          continue
        kp = max(k - 5, 0)
        f_p = np.concatenate([hand_pos[k, e], obs[k, e, 27:34], tgt_obs[k, e] - hand_pos[k, e], [close[k, e]],
                              site[k, e] - s0, (site[k, e] - site[kp, e]) / (5 * DT), obs[k, e, 34:40]])
        f_c = np.concatenate([[float(valid[k, e]), obs[k, e, 54]], (est[k, e] - e0) * valid[k, e],
                              (est[k, e] - site[k, e]) * valid[k, e], obs[k, e, 60:63] * valid[k, e]])
        r[f"P@{dl}"] = f_p.tolist()
        r[f"C@{dl}"] = f_c.tolist()
        r[f"pre_rise@{dl}"] = bool(t_rise < 0 or k < t_rise)
    rows.append(r)
  return rows


def fit(X, y, lam=1.0):
  mu, sd = X.mean(0), X.std(0) + 1e-6
  Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
  w = np.zeros(Z.shape[1])
  for _ in range(60):  # Newton, L2
    p = 1 / (1 + np.exp(-Z @ w))
    g = Z.T @ (p - y) + lam * np.r_[0, w[1:]]
    H = (Z * (p * (1 - p))[:, None]).T @ Z + lam * np.diag(np.r_[0, np.ones(len(w) - 1)])
    w -= np.linalg.solve(H, g)
  return lambda Xn: 1 / (1 + np.exp(-np.column_stack([np.ones(len(Xn)), (Xn - mu) / sd]) @ w))


def auc(s, y):
  y = np.asarray(y, bool)
  if y.all() or (~y).all():
    return float("nan")
  r = np.argsort(np.argsort(s)) + 1
  return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def feats(rows, fs, dl):
  out = []
  for r in rows:
    v = []
    if "P" in fs:
      v += r[f"P@{dl}"]
    if "C" in fs:
      v += r[f"C@{dl}"]
    out.append(v)
  return np.array(out, float)


def evaluate(train, test, fs, dl, label):
  """Probe trained on `train`, scored on `test`; threshold set on train at the false-alarm budget on kept."""
  Xtr, Xte = feats(train, fs, dl), feats(test, fs, dl)
  ytr = np.array([label(r) for r in train], float)
  yte = np.array([label(r) for r in test], bool)
  f = fit(Xtr, ytr)
  s_tr, s_te = f(Xtr), f(Xte)
  ok_tr = np.array([r["kept"] for r in train])
  thr = np.quantile(s_tr[ok_tr], 1 - args.fa) if ok_tr.any() else 0.5
  flag = s_te > thr
  kept_te = np.array([r["kept"] for r in test])
  return dict(auc=auc(s_te, yte), n=len(test), pos=int(yte.sum()), caught=int((flag & yte).sum()),
              false_alarm_kept=int((flag & kept_te).sum()), kept=int(kept_te.sum()),
              lead_s=float(np.median([(r["t_rise"] - (r["t_close"] + round(dl / DT))) * DT for r, fl, yy in
                                      zip(test, flag, yte) if fl and yy and r["t_rise"] >= 0] or [np.nan])))


def main():
  rows = []
  for pol in ("v17b", "v19c"):
    for obj in OBJS:
      tag = f"{pol}_{obj}_s1"
      for eng, files in (("mj", [f"mj_{tag}", f"rep/mj_{tag}"]), ("is", [f"is_{tag}", f"rep/is_{tag}"])):
        for i, fn in enumerate(files):
          p = Path(args.runs) / f"{fn}_trace.npz"
          if p.exists():
            rows += one_file(p, eng, pol, obj, i)
  L = ["# Step 32A part 1 · Is a bad grasp visible to the robot before the object rises? (offline)", "",
       "Features: robot-observable only (encoders, own hand command, FK grasp site, IMU, delivered camera estimate). "
       "Labels: simulator state, offline. Decision at t_close + delta (robot-known closing instant).", ""]
  # 1. timing of the sideways state (labels only)
  L += ["## 1. When does a narrow cylinder become sideways, relative to its rise?", "",
        "| engine | object | lifted | sideways at rise | of those sideways ≥ 0.2 s before rise | median rise − first sideways s |"
        " t_close found | median rise − t_close s |", "|---" * 8 + "|"]
  timing = {}
  for eng in ("mj", "is"):
    for obj in OBJS:
      rr = [r for r in rows if r["eng"] == eng and r["obj"] == obj and r["pol"] == "v17b"]
      lif = [r for r in rr if r["lifted"]]
      sd = [r for r in lif if r["side_at_rise"]]
      early = [r for r in sd if 0 <= r["t_side"] <= r["t_rise"] - 10]
      lead = [(r["t_rise"] - r["t_side"]) * DT for r in sd if r["t_side"] >= 0]
      tc = [r for r in lif if r["t_close"] >= 0]
      lc = [(r["t_rise"] - r["t_close"]) * DT for r in tc]
      timing[f"{eng}_{obj}"] = dict(lifted=len(lif), side=len(sd), early=len(early),
                                    lead=float(np.median(lead)) if lead else None, tclose=len(tc),
                                    rise_minus_close=float(np.median(lc)) if lc else None)
      t = timing[f"{eng}_{obj}"]
      fm = lambda v: "—" if v is None else f"{v:.2f}"
      L.append(f"| {eng} | {obj} | {len(lif)} | {len(sd)} | {len(early)} | {fm(t['lead'])} | {len(tc)}/{len(lif)} | "
               f"{fm(t['rise_minus_close'])} |")
  # 2. probes
  labels = {"not kept": lambda r: not r["kept"], "sideways at rise": lambda r: r["side_at_rise"]}
  res = {}
  L += ["", "## 2. Probes (logistic, L2). Positives = label; threshold from training at "
        f"{int(100 * args.fa)}% false alarms on kept grasps", "",
        "Rows: v17b cylinders, decision before the rise only (envs already risen at the decision instant are dropped). "
        "'caught' = positives flagged; 'FA kept' = kept grasps flagged; lead = median time from decision to rise for "
        "caught positives.", ""]
  for lab_name, lab in labels.items():
    L += [f"### label: {lab_name}", "", "| split | features | delta s | n | pos | AUC | caught | FA kept / kept | lead s |",
          "|---" * 9 + "|"]
    for dl in DELTAS:
      base = [r for r in rows if r["obj"].startswith("cyl") and f"P@{dl}" in r and r[f"pre_rise@{dl}"]]
      if lab_name == "sideways at rise":
        base = [r for r in base if r["lifted"]]
      for fs in ("P", "C", "PC"):
        out = {}
        # within engine, grouped 4-fold by start layout (env id), v17b
        for eng in ("mj", "is"):
          rr = [r for r in base if r["eng"] == eng and r["pol"] == "v17b"]
          sc = {"auc": [], "caught": 0, "pos": 0, "fa": 0, "kept": 0, "n": 0, "lead": []}
          for f in range(4):
            te_ = [r for r in rr if r["env"] % 4 == f]
            tr_ = [r for r in rr if r["env"] % 4 != f]
            o = evaluate(tr_, te_, fs, dl, lab)
            sc["auc"].append(o["auc"]); sc["caught"] += o["caught"]; sc["pos"] += o["pos"]
            sc["fa"] += o["false_alarm_kept"]; sc["kept"] += o["kept"]; sc["n"] += o["n"]; sc["lead"].append(o["lead_s"])
          out[f"{eng} CV"] = dict(auc=float(np.nanmean(sc["auc"])), caught=sc["caught"], pos=sc["pos"], fa=sc["fa"],
                                  kept=sc["kept"], n=sc["n"], lead=float(np.nanmedian(sc["lead"])))
        # cross engine and cross policy (held-out layouts: train on even env ids, test on odd)
        for name, trs, tes in (("mj→is", ("mj", "v17b"), ("is", "v17b")), ("is→mj", ("is", "v17b"), ("mj", "v17b")),
                               ("v17b→v19c (mj)", ("mj", "v17b"), ("mj", "v19c")),
                               ("v17b→v19c (is)", ("is", "v17b"), ("is", "v19c"))):
          tr_ = [r for r in base if (r["eng"], r["pol"]) == trs and r["env"] % 2 == 0]
          te_ = [r for r in base if (r["eng"], r["pol"]) == tes and r["env"] % 2 == 1]
          o = evaluate(tr_, te_, fs, dl, lab)
          out[name] = dict(auc=o["auc"], caught=o["caught"], pos=o["pos"], fa=o["false_alarm_kept"], kept=o["kept"],
                           n=o["n"], lead=o["lead_s"])
        res[f"{lab_name}|{fs}|{dl}"] = out
        for split, o in out.items():
          L.append(f"| {split} | {fs} | {dl} | {o['n']} | {o['pos']} | {o['auc']:.2f} | {o['caught']} | "
                   f"{o['fa']}/{o['kept']} | {o['lead']:.2f} |")
    L.append("")
  (OUT / "report.md").write_text("\n".join(L))
  (OUT / "summary.json").write_text(json.dumps(dict(timing=timing, probes=res), indent=1))
  print("\n".join(L[:20]))


if __name__ == "__main__":
  main()
