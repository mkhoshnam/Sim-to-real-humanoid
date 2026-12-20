"""Step 33 (offline, CPU): how predictable is a grasp outcome at all, and how much of the gap between two physics engines
is plain randomness?

Data (frozen policies, same start states, no training):
- same-start replicates: output/vla/q31b2/runs/{,rep/}<eng>_<pol>_<obj>_s1_trace.npz, output/vla/q32a/reps (MuJoCo v17b
  r1-8), output/vla/q33/reps (Isaac v17b r1-8, V19c both engines).
- fresh-layout probe data: output/vla/q32a/runs (seed 1 = train, seed 2 = test, with robot shape features).

Parts
1. Replicate ceiling per engine / policy / object / outcome, with bootstrap CI over layouts and convergence in R.
2. Where the information is: AUC over decision time for (a) the replicate ceiling (valid before runs diverge), (b) an
   offline PRIVILEGED predictor on simulator state (analysis only: it says what is knowable in principle, it never
   drives anything), (c) the ROBOT-SIDE predictor of Step 32A (own camera shape features + proprioception).
3. Cross-engine split on matched starts: global bias, layout-specific engine difference and replicate noise; run-pair
   disagreement rates (MuJoCo-MuJoCo, Isaac-Isaac, MuJoCo-Isaac).
4. Robot-side monitor transfer between engines, with and without label-free feature re-standardisation on unlabeled
   target-engine robot data (no target labels).

HARD RULE: simulator state is used only for labels, the ceiling and the offline privileged reference. Robot-side
features are the Step 32A ones (feas_q32a_shape.one_file).

Usage: .venv/bin/python -B scripts/vla/q24/predictability_q33.py [--out output/vla/q33/report]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze_q31b2 as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "output/vla/q33/report"))
ap.add_argument("--boot", type=int, default=400)
ap.add_argument("--skip_probes", action="store_true")
args = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0], "--out", str(ROOT / "output/vla/q32a/report")]
import feas_q32a_shape as QF  # noqa: E402  (robot-side features of Step 32A; its argparse must not see our args)
sys.argv = _argv

OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
DT = 0.02
TOPPLE = 45.0
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
OUTCOMES = ("kept", "lifted", "topple")
TAUS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6]
RNG = np.random.default_rng(0)
R31, R32, R33 = ROOT / "output/vla/q31b2/runs", ROOT / "output/vla/q32a/reps", ROOT / "output/vla/q33/reps"


def rep_files(eng, pol, obj):
  f = [R31 / f"{eng}_{pol}_{obj}_s1_trace.npz", R31 / f"rep/{eng}_{pol}_{obj}_s1_trace.npz"]
  if eng == "mj" and pol == "v17b":
    f += [R32 / f"mj_v17b_{obj}_s1_r{r}_trace.npz" for r in range(1, 9)]
  f += [R33 / f"{eng}_{pol}_{obj}_s1_r{r}_trace.npz" for r in range(1, 10)]
  return [p for p in f if p.exists()]


def auc(s, y):
  y = np.asarray(y, bool)
  if y.all() or (~y).all():
    return float("nan")
  s = np.asarray(s, float)
  _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
  r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.0
  r = (np.bincount(inv, weights=r) / cnt)[inv]
  return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def labels(d):
  """Per env: kept, lifted (3 cm rise), topple (tilt > 45 deg before the rise), first contact step, wrist path."""
  al = d["alive"]
  te = al.sum(0)
  tl = A.tilt_deg(d["obj_quat"])
  dz = d["obj_pos"][..., 2] - d["obj_pos"][0, :, 2]
  N = al.shape[1]
  out = {k: np.zeros(N, bool) for k in OUTCOMES}
  out["kept"] = d["kept"].astype(bool)
  tc = np.full(N, -1)
  c = d["contact"] & al[..., None]
  for e in range(N):
    n = int(te[e])
    rise = np.nonzero(dz[:n, e] > A.RISE)[0]
    tr = int(rise[0]) if len(rise) else -1
    out["lifted"][e] = tr >= 0
    out["topple"][e] = bool((tl[: (tr if tr >= 0 else n), e] > TOPPLE).any())
    anyc = c[:n, e].any(-1)
    tc[e] = int(np.argmax(anyc)) if anyc.any() else -1
  out["t_contact"] = tc
  return out


def arrival(d):
  """Pinch point (thumb tip + mean finger tip)/2 minus object position at first finger contact (world, m)."""
  out = np.full((d["alive"].shape[1], 3), np.nan)
  c = (d["contact"] & d["alive"][..., None]).any(-1)
  for e in range(out.shape[0]):
    if c[:, e].any():
      k = int(np.argmax(c[:, e]))
      t = d["tips"][k, e]
      out[e] = (t[0] + t[1:3].mean(0)) / 2 - d["obj_pos"][k, e]
  return out


_CACHE = {}


def load_reps(eng, pol, obj):
  key = (eng, pol, obj)
  if key in _CACHE:
    return _CACHE[key]
  fs = rep_files(eng, pol, obj)
  Y = {k: [] for k in OUTCOMES}
  W, AL, TC, AR = [], [], [], []
  for f in fs:
    d = A.load(f, eng)
    lb = labels(d)
    AR.append(arrival(d))
    for k in OUTCOMES:
      Y[k].append(lb[k])
    W.append(d["tips"][:, :, 3])
    AL.append(d["alive"])
    TC.append(lb["t_contact"])
  r = None
  if fs:
    r = dict(files=[str(f.relative_to(ROOT)) for f in fs], Y={k: np.stack(v).astype(float) for k, v in Y.items()},
             W=np.stack(W), AL=np.stack(AL), TC=np.stack(TC), AR=np.stack(AR))
  _CACHE[key] = r
  return r


def loo_auc(Y, cols=None):
  if cols is not None:
    Y = Y[:, cols]
  R_ = Y.shape[0]
  s = ((Y.sum(0)[None] - Y) / (R_ - 1)).ravel()
  return auc(s, Y.ravel().astype(bool))


def part1(L, res):
  L += ["## 1. Replicate ceiling (same start, same engine, same policy)", "",
        "Each run is scored by the outcome rate of the other R−1 runs of its layout (leave-one-run-out). This is what an "
        "ideal predictor that decides before the runs diverge can reach. CI: 95% bootstrap over layouts. 'R=3/5' = mean "
        "over random subsets of the runs (convergence check). Divergence: first step at which any replicate's wrist "
        "differs by > 1 mm, relative to the first finger contact (median over layouts; negative = before contact).", "",
        "| engine | policy | object | outcome | R | base | deterministic layouts | ceiling AUC [95% CI] | R=3 | R=5 | "
        "diverge vs contact (s) | layouts diverging > 0.1 s before contact |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]
  for pol in ("v17b", "v19c"):
    for eng in ("mj", "is"):
      for obj in OBJS:
        rp = load_reps(eng, pol, obj)
        if rp is None or len(rp["files"]) < 3:
          continue
        W, AL, TC = rp["W"], rp["AL"], rp["TC"]
        gap = np.linalg.norm(W - W[0:1], axis=-1).max(0) * AL.all(0)
        N = gap.shape[1]
        div = np.array([np.argmax(gap[:, e] > 1e-3) if (gap[:, e] > 1e-3).any() else -1 for e in range(N)])
        tc0 = np.where(TC.min(0) >= 0, TC.min(0), -1)  # earliest contact among replicates
        ok = (div >= 0) & (tc0 >= 0)
        dv = (div[ok] - tc0[ok]) * DT
        dmed = float(np.median(dv)) if ok.any() else float("nan")
        early = f"{int((dv < -0.1).sum())}/{int(ok.sum())}"
        for k in OUTCOMES:
          Y = rp["Y"][k]
          R_, _ = Y.shape
          p = Y.mean(0)
          det = int(((p == 0) | (p == 1)).sum())
          c = loo_auc(Y)
          bs = [loo_auc(Y, RNG.integers(0, N, N)) for _ in range(args.boot)]
          lo, hi = np.nanpercentile(bs, [2.5, 97.5])
          sub = {}
          for rr in (3, 5):
            if R_ > rr:
              sub[rr] = float(np.nanmean([loo_auc(Y[RNG.choice(R_, rr, replace=False)]) for _ in range(30)]))
            else:
              sub[rr] = float("nan")
          res[f"ceiling|{eng}|{pol}|{obj}|{k}"] = dict(R=R_, N=N, base=float(Y.mean()), det=det, auc=c, lo=float(lo),
                                                        hi=float(hi), r3=sub[3], r5=sub[5], div_med=dmed, early=early)
          L.append(f"| {eng} | {pol} | {obj} | {k} | {R_} | {Y.mean():.2f} | {det}/{N} | {c:.2f} [{lo:.2f}, {hi:.2f}] | "
                   f"{sub[3]:.2f} | {sub[5]:.2f} | {dmed:+.2f} | {early} |")


def part3(L, res):
  L += ["", "## 3. MuJoCo vs Isaac on matched starts: how much of the gap is randomness?", "",
        "Per layout e: outcome rate p_mj(e), p_is(e) over the replicates. Run-pair disagreement = chance that two runs of "
        "the same layout end differently (within-engine pairs use distinct runs). If the engines were identical up to "
        "noise, MuJoCo–Isaac disagreement would equal the mean of the two within-engine rates; the excess is exactly "
        "mean_e (p_mj − p_is)², split below into a global rate shift and a layout-specific part (noise-corrected). "
        "'Cross AUC' scores every Isaac run by p_mj of its layout (no Isaac data used); compare with the Isaac "
        "leave-one-out ceiling. Disattenuated r = correlation of p_mj and p_is corrected for replicate noise "
        "(split-half reliability).", "",
        "| policy | object | outcome | R mj / is | base mj / is | disagree mj-mj | is-is | mj-is | excess | of which "
        "global shift | layout-specific (noise-corr.) | Isaac ceiling | cross AUC (p_mj → is) | r | disattenuated r | "
        "arrival difference mj–is (mm) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
  for pol in ("v17b", "v19c"):
    for obj in OBJS:
      a, b = load_reps("mj", pol, obj), load_reps("is", pol, obj)
      if a is None or b is None or len(a["files"]) < 3 or len(b["files"]) < 3:
        continue
      for k in OUTCOMES:
        Ym, Yi = a["Y"][k], b["Y"][k]
        Rm, Ri = Ym.shape[0], Yi.shape[0]
        pm, pi = Ym.mean(0), Yi.mean(0)
        # unbiased within-engine pair disagreement: 2 p(1-p) R/(R-1)
        dmm = float(np.mean(2 * pm * (1 - pm) * Rm / (Rm - 1)))
        dii = float(np.mean(2 * pi * (1 - pi) * Ri / (Ri - 1)))
        dmi = float(np.mean(pm * (1 - pi) + pi * (1 - pm)))
        exc = dmi - (dmm + dii) / 2
        delta = pm - pi
        glob = float(delta.mean() ** 2)
        noise = float(np.mean(pm * (1 - pm) / (Rm - 1) + pi * (1 - pi) / (Ri - 1)))
        lay = float(delta.var() - noise)
        ceil_i = loo_auc(Yi)
        arr_d = float(np.nanmedian(np.linalg.norm(np.nanmean(a["AR"], 0) - np.nanmean(b["AR"], 0), axis=-1))) * 1000
        cross = auc(np.repeat(pm[None], Ri, 0).ravel(), Yi.ravel().astype(bool))

        def rel(Y):
          rs = []
          for _ in range(30):
            pr = RNG.permutation(Y.shape[0])
            h1, h2 = Y[pr[: len(pr) // 2]].mean(0), Y[pr[len(pr) // 2:]].mean(0)
            if h1.std() > 0 and h2.std() > 0:
              rs.append(np.corrcoef(h1, h2)[0, 1])
          r = float(np.mean(rs)) if rs else float("nan")
          return 2 * r / (1 + r) if r > 0 else float("nan")

        r = float(np.corrcoef(pm, pi)[0, 1]) if pm.std() > 0 and pi.std() > 0 else float("nan")
        rm_, ri_ = rel(Ym), rel(Yi)
        rd = r / np.sqrt(rm_ * ri_) if np.isfinite(rm_) and np.isfinite(ri_) else float("nan")
        res[f"xeng|{pol}|{obj}|{k}"] = dict(Rm=Rm, Ri=Ri, bm=float(pm.mean()), bi=float(pi.mean()), dmm=dmm, dii=dii,
                                             dmi=dmi, excess=exc, glob=glob, layout=lay, ceil_is=ceil_i, cross=cross,
                                             r=r, rel_m=rm_, rel_i=ri_, r_dis=float(rd), arrival_diff_mm=arr_d)
        L.append(f"| {pol} | {obj} | {k} | {Rm} / {Ri} | {pm.mean():.2f} / {pi.mean():.2f} | {dmm:.3f} | {dii:.3f} | "
                 f"{dmi:.3f} | {exc:+.3f} | {glob:.3f} | {lay:+.3f} | {ceil_i:.2f} | {cross:.2f} | {r:.2f} | {rd:.2f} | {arr_d:.1f} |")


# ---------------- part 2 and 4: decision-time predictors on fresh layouts ----------------
def priv_feats(d, e, k, t_close):
  """OFFLINE simulator-state reference features at step k (analysis only)."""
  op, oq, tips, c = d["obj_pos"], d["obj_quat"], d["tips"], d["contact"]
  tl = A.tilt_deg(oq[:, e])
  k5 = max(k - 5, 0)
  thb, fng, wr = tips[k, e, 0], tips[k, e, 1:3].mean(0), tips[k, e, 3]
  pin = (thb + fng) / 2
  return [tl[k], (tl[k] - tl[k5]) / (5 * DT), tl[: k + 1].max(), *(op[k, e] - op[0, e]), *((op[k, e] - op[k5, e]) / (5 * DT)),
          *(wr - op[k, e]), *(pin - op[k, e]), *(thb - op[k, e]), *(fng - op[k, e]),
          *c[k, e].astype(float), *c[: k + 1, e].any(0).astype(float), float(d["d_g"][k, e]), *d["hand_q"][k, e],
          float(d["half_h"]) * 2]


def probe_rows():
  QF.DELAYS = TAUS
  rows = []
  for eng in ("mj", "is"):
    for p in sorted((ROOT / "output/vla/q32a/runs").glob(f"{eng}_*_trace.npz")):
      if "lying" in p.name:
        continue
      rr = QF.one_file(p, eng)
      d = A.load(p, eng)
      lb = labels(d)
      for r in rr:
        e = r["env"]
        r["topple45"] = bool(lb["topple"][e])
        if r["t_close"] < 0:
          continue
        for tau in TAUS:
          k = r["t_close"] + int(round(tau / DT))
          if f"P@{tau}" in r:
            r[f"Q@{tau}"] = [float(x) for x in priv_feats(d, e, k, r["t_close"])]
      rows += rr
  return rows


def fitw(Xtr, y, lam=3.0, mu=None, sd=None):
  mu = np.nanmean(Xtr, 0) if mu is None else mu
  sd = np.nanstd(Xtr, 0) + 1e-6 if sd is None else sd
  Z = np.column_stack([np.ones(len(Xtr)), np.nan_to_num((Xtr - mu) / sd)])
  w = np.zeros(Z.shape[1])
  for _ in range(60):
    p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
    g = Z.T @ (p - y) + lam * np.r_[0, w[1:]]
    H = (Z * (p * (1 - p))[:, None]).T @ Z + lam * np.diag(np.r_[0, np.ones(len(w) - 1)])
    w -= np.linalg.solve(H, g)
  return w, mu, sd


def mlp_auc(Xtr, ytr, Xte, yte, seeds=3):
  """Small nonlinear reference (torch MLP, CPU, fixed schedule, mean of 3 seeds)."""
  import torch
  mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-6
  a = torch.tensor(np.nan_to_num((Xtr - mu) / sd), dtype=torch.float32)
  b = torch.tensor(np.nan_to_num((Xte - mu) / sd), dtype=torch.float32)
  y = torch.tensor(ytr, dtype=torch.float32)
  out = []
  for sd_ in range(seeds):
    torch.manual_seed(sd_)
    net = torch.nn.Sequential(torch.nn.Linear(a.shape[1], 64), torch.nn.ELU(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(64, 64), torch.nn.ELU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(300):
      opt.zero_grad()
      loss = torch.nn.functional.binary_cross_entropy_with_logits(net(a)[:, 0], y)
      loss.backward()
      opt.step()
    net.eval()
    with torch.no_grad():
      out.append(net(b)[:, 0].numpy())
  return auc(np.mean(out, 0), yte)


def score(w, mu, sd, X):
  return np.column_stack([np.ones(len(X)), np.nan_to_num((X - mu) / sd)]) @ w


def feats(rows, fs, tau):
  return np.array([sum(([*r[f"{f}@{tau}"]] for f in fs), []) for r in rows], float)


LAB = {"topple": lambda r: r["topple45"], "not kept": lambda r: not r["kept"]}


def sel(rows, eng, pol, seed, tau):
  return [r for r in rows if (r["eng"], r["pol"], r["seed"]) == (eng, pol, seed) and f"P@{tau}" in r and r[f"pre@{tau}"]]


def part2(L, res, rows):
  L += ["", "## 2. Where the information is: decision time after the robot-known closing instant (fresh layouts)", "",
        "Train on seed-1 layouts, test on seed-2 layouts, same engine, v17b, all four upright objects. Decision at "
        "t_close + τ; only decisions before the 3 cm rise count. ROBOT = Step 32A features (own camera shape + "
        "proprioception). PRIVILEGED = offline simulator state (object tilt and motion, hand–object geometry, contact "
        "flags, finger angles): a reference for what is knowable, never usable by the robot. CEILING = replicate "
        "ceiling of part 1 pooled over objects (valid only before runs diverge, i.e. about first contact). "
        "AUC pairs are logistic / small MLP.", "",
        "| engine | label | τ s | n | positives | ROBOT AUC (lin / MLP) | PRIVILEGED AUC (lin / MLP) | ROBOT+PRIV AUC (lin) | "
        "pooled replicate ceiling |",
        "|---|---|---|---|---|---|---|---|---|"]
  for eng in ("mj", "is"):
    for ln, lab in LAB.items():
      k = "topple" if ln == "topple" else "kept"
      # pooled ceiling over the four objects
      sc, yy = [], []
      for obj in OBJS:
        rp = load_reps(eng, "v17b", obj)
        if rp is None or len(rp["files"]) < 3:
          continue
        Y = rp["Y"][k]
        if ln == "not kept":
          Y = 1 - Y
        R_ = Y.shape[0]
        sc.append(((Y.sum(0)[None] - Y) / (R_ - 1)).ravel())
        yy.append(Y.ravel())
      ceil = auc(np.concatenate(sc), np.concatenate(yy).astype(bool)) if sc else float("nan")
      for tau in TAUS:
        tr, te = sel(rows, eng, "v17b", 1, tau), sel(rows, eng, "v17b", 2, tau)
        if len(tr) < 50 or len(te) < 50:
          continue
        ytr = np.array([lab(r) for r in tr], float)
        yte = np.array([lab(r) for r in te], bool)
        o = {}
        for nm, fs in (("robot", "SP"), ("priv", "Q"), ("both", "SPQ")):
          w, mu, sd = fitw(feats(tr, fs, tau), ytr)
          o[nm] = auc(score(w, mu, sd, feats(te, fs, tau)), yte)
        o["priv_mlp"] = mlp_auc(feats(tr, "Q", tau), ytr, feats(te, "Q", tau), yte)
        o["robot_mlp"] = mlp_auc(feats(tr, "SP", tau), ytr, feats(te, "SP", tau), yte)
        res[f"time|{eng}|{ln}|{tau}"] = dict(n=len(te), pos=int(yte.sum()), ceiling=ceil, **o)
        L.append(f"| {eng} | {ln} | {tau} | {len(te)} | {int(yte.sum())} | {o['robot']:.2f} / {o['robot_mlp']:.2f} | "
                 f"{o['priv']:.2f} / {o['priv_mlp']:.2f} | {o['both']:.2f} | {ceil:.2f} |")


def part4(L, res, rows, fa=0.10):
  L += ["", "## 4. Robot-side monitor across engines, with label-free re-standardisation", "",
        "Probe on ROBOT features (S+P) trained on source-engine layouts of one seed; threshold at 10% false alarms on the "
        "source's kept grasps. Tested on target-engine layouts of the other seed (both directions of the seed split). 'restd' = at test time each feature is "
        "standardised with the mean/std of UNLABELED target-engine robot data (target runs of the training seed; no target "
        "outcome used). 'within' = trained and thresholded in the target engine (reference). False-alarm rate is on kept grasps "
        "of the target test set (goal 10%).", "",
        "| source → target | label | τ s | within AUC | within FA | transfer AUC | transfer FA | caught | restd AUC | "
        "restd FA | caught |", "|---|---|---|---|---|---|---|---|---|---|---|"]
  for (src, tgt), (s_tr, s_te) in [(e, sp) for sp in ((1, 2), (2, 1)) for e in (("mj", "is"), ("is", "mj"))]:
    for ln, lab in LAB.items():
      for tau in (0.2, 0.4):
        tr, te = sel(rows, src, "v17b", s_tr, tau), sel(rows, tgt, "v17b", s_te, tau)
        tw = sel(rows, tgt, "v17b", s_tr, tau)
        if min(len(tr), len(te), len(tw)) < 50:
          continue
        ytr = np.array([lab(r) for r in tr], float)
        yte = np.array([lab(r) for r in te], bool)
        kte = np.array([r["kept"] for r in te])
        Xtr, Xte, Xtw = feats(tr, "SP", tau), feats(te, "SP", tau), feats(tw, "SP", tau)

        def evaluate(w, mu, sd, thr_scores_kept, mu_t=None, sd_t=None):
          thr = np.quantile(thr_scores_kept, 1 - fa)
          s = score(w, mu if mu_t is None else mu_t, sd if sd_t is None else sd_t, Xte)
          fl = s > thr
          return auc(s, yte), float((fl & kte).sum() / max(kte.sum(), 1)), int((fl & yte).sum())

        ktr = np.array([r["kept"] for r in tr])
        w, mu, sd = fitw(Xtr, ytr)
        a_t = evaluate(w, mu, sd, score(w, mu, sd, Xtr[ktr]))
        mu_t, sd_t = np.nanmean(Xtw, 0), np.nanstd(Xtw, 0) + 1e-6
        a_r = evaluate(w, mu, sd, score(w, mu, sd, Xtr[ktr]), mu_t, sd_t)
        ytw = np.array([lab(r) for r in tw], float)
        ktw = np.array([r["kept"] for r in tw])
        w2, mu2, sd2 = fitw(Xtw, ytw)
        a_w = evaluate(w2, mu2, sd2, score(w2, mu2, sd2, Xtw[ktw]))
        res[f"xfer|{src}->{tgt}|s{s_tr}->s{s_te}|{ln}|{tau}"] = dict(within=a_w, transfer=a_t, restd=a_r,
                                                                     pos=int(yte.sum()), n=len(te))
        L.append(f"| {src} → {tgt} (s{s_tr}→s{s_te}) | {ln} | {tau} | {a_w[0]:.2f} | {a_w[1]:.2f} | {a_t[0]:.2f} | {a_t[1]:.2f} | {a_t[2]} | "
                 f"{a_r[0]:.2f} | {a_r[1]:.2f} | {a_r[2]} |")


JIT = ROOT / "output/vla/q33/jit"
DELTAS = [1, 2, 5, 10, 20, 40]


def part5(L, res):
  L += ["", "## 5. How precisely must the start be known? (MuJoCo, v17b, object start shifted by δ mm)", "",
        "For each layout, K runs with the object shifted by δ mm in a random direction (rest of the layout identical). "
        "'Exact-start predictor' scores each shifted run by the outcome rate of the 10 unshifted replicates of its "
        "layout: an ideal predictor that knows the nominal start perfectly but not the δ error. 'Within-δ LOO' scores "
        "each run by the other shifted runs of its layout (an ideal predictor that knows the start only to ±δ). "
        "δ = 0 is the replicate ceiling of part 1. For scale: the robot's camera estimate error just before contact "
        "had std (0.8, 1.3, 0.9) cm per axis in Step 32A (MuJoCo), i.e. about 10–20 mm.", "",
        "'Arrival shift' = median distance between the pinch point relative to the object at first contact in the "
        "shifted run and its mean over the unshifted replicates (the policy re-aims, so it is smaller than δ). Compare "
        "with the MuJoCo–Isaac arrival difference in part 3.", "",
        "| object | outcome | δ mm | arrival shift mm | K | base | exact-start predictor AUC [95% CI] | within-δ LOO AUC | "
        "corr(p_δ, p_0) |", "|---|---|---|---|---|---|---|---|---|"]
  for obj in OBJS:
    rp = load_reps("mj", "v17b", obj)
    if rp is None:
      continue
    for k in OUTCOMES:
      Y0 = rp["Y"][k]
      p0 = Y0.mean(0)
      N = Y0.shape[1]
      c0 = loo_auc(Y0)
      a0 = np.nanmean(rp["AR"], 0)
      s0 = float(np.nanmedian(np.linalg.norm(rp["AR"] - a0[None], axis=-1))) * 1000
      L.append(f"| {obj} | {k} | 0 | {s0:.1f} | {Y0.shape[0]} | {Y0.mean():.2f} | {c0:.2f} (replicate ceiling) | {c0:.2f} | "
               "1.00 |")
      for dl in DELTAS:
        fs = sorted(JIT.glob(f"mj_v17b_{obj}_s1_d{dl}_k*_trace.npz"))
        if len(fs) < 2:
          continue
        key = ("jit", obj, dl)
        if key not in _CACHE:
          ds = [A.load(f, "mj") for f in fs]
          lbs = [labels(d) for d in ds]
          _CACHE[key] = {"files": [str(f.relative_to(ROOT)) for f in fs],
                         "Y": {kk: np.stack([lb[kk] for lb in lbs]).astype(float) for kk in OUTCOMES},
                         "AR": np.stack([arrival(d) for d in ds])}
          del ds
        Yd = _CACHE[key]["Y"][k]
        K = Yd.shape[0]
        ex = auc(np.repeat(p0[None], K, 0).ravel(), Yd.ravel().astype(bool))
        bs = []
        for _ in range(args.boot):
          cols = RNG.integers(0, N, N)
          bs.append(auc(np.repeat(p0[cols][None], K, 0).ravel(), Yd[:, cols].ravel().astype(bool)))
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        wl = loo_auc(Yd) if K > 2 else float("nan")
        pd_ = Yd.mean(0)
        cr = float(np.corrcoef(pd_, p0)[0, 1]) if pd_.std() > 0 and p0.std() > 0 else float("nan")
        a0 = np.nanmean(rp["AR"], 0)
        sh = float(np.nanmedian(np.linalg.norm(_CACHE[key]["AR"] - a0[None], axis=-1))) * 1000
        res[f"jit|{obj}|{k}|{dl}"] = dict(K=K, base=float(Yd.mean()), exact=ex, lo=float(lo), hi=float(hi), loo=wl, corr=cr,
                                          arrival_shift_mm=sh)
        L.append(f"| {obj} | {k} | {dl} | {sh:.1f} | {K} | {Yd.mean():.2f} | {ex:.2f} [{lo:.2f}, {hi:.2f}] | {wl:.2f} | "
                 f"{cr:.2f} |")


def main():
  L = ["# Step 33 · Predictability ceiling and engine gap (offline; frozen policies; same starts)", ""]
  res = {}
  part1(L, res)
  part5(L, res)
  if not args.skip_probes:
    rows = probe_rows()
    part2(L, res, rows)
  part3(L, res)
  if not args.skip_probes:
    part4(L, res, rows)
  L += ["", "Files: " + ", ".join(sorted({f for v in _CACHE.values() if v for f in v["files"]}))[:3000]]
  (OUT / "report.md").write_text("\n".join(L))
  (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
  print("\n".join(L[:-1]))


if __name__ == "__main__":
  main()
