"""Step 31B.1 feasibility screen (offline, read-only, CPU): are tall-cylinder grasp failures predictable from
robot-observable signals early enough to act?

Data: the repeat-0 traces of Step 31A2 (output/vla/q31a2/*_{n,h}_112*_r0_trace.npz + .json), 4 stresses x 2 hold arms
x 8 seeds x 64 envs. Nothing is simulated or trained here.

Separation of information (HARD RULE):
- PREDICTORS use only what the robot has: the actor observation (encoders, IMU, own last action, camera object/plate
  estimates with validity and age), its own commands (cmd, gc) and encoder FK of the grasp site (MJCF chain).
  Decision instants are robot-known: near20 = first valid estimate with the FK grasp site within 20 cm of it;
  close = first step with a valid estimate, the grip command rising above -0.9 and the site within 10 cm (v2, after the
  independent review; v1 used the first gc > -0.9, which often fell during the approach before a reopen).
- v3 excludes raw masks. Tracker age is elapsed time since acceptance, not since image capture.
- LABELS and TIMELINES (reach, first disturbance, tip, lift, correct track) use simulator poses OFFLINE ONLY.

Usage:  .venv/bin/python -B scripts/vla/q24/feas_q31b.py [--out output/vla/q31b1_v3]
"""
import argparse
import glob
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(ROOT / "output/vla/q31a2"))
ap.add_argument("--out", default=str(ROOT / "output/vla/q31b1_v3"))
ap.add_argument("--lat", default="0.10,0.20,0.30", help="reaction budgets [s] (delivery latency + command + actuator)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
DT = 0.02
TALL = (0.023, 0.070)
LAT = [float(x) for x in args.lat.split(",")]

from g1pp import safety as SF  # noqa: E402

spec = json.load(open(ROOT / "output/deploy/v17b5400/deploy_spec.json"))
OBS_J = spec["observation"]["obs_joint_names"]
DEF = torch.tensor([spec["joints"][n]["default_pos"] for n in OBS_J], dtype=torch.float32)
FK = SF.ChainFK(SF.Chain.load(str(ROOT / "output/vla/q30/right_grasp_chain.json")), OBS_J, "cpu")
HAND = slice(10, 17)  # obs joint order: thumb0,1,2, middle0,1, index0,1
# cmd = target[arm_ids (9) + hand_ids (7)]; hand order in cmd: thumb0,1,2, index0,1, middle0,1 -> reorder to obs order
CMD_HAND = [9, 10, 11, 14, 15, 12, 13]


def tilt_deg(q):  # wxyz -> angle between body z and world z
    x, y = q[..., 1], q[..., 2]
    return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def quat_apply(q, v):  # q [...,4] wxyz, v [...,3]
    u, w = q[..., 1:], q[..., :1]
    return v + 2 * np.cross(u, w * v + np.cross(u, v))


def first(mask, start=0):
    idx = np.nonzero(mask[start:])[0]
    return int(idx[0]) + start if len(idx) else -1


rows = []
for jf in sorted(glob.glob(f"{args.src}/*_112*_r0.json")):
    tf = jf.replace(".json", "_trace.npz")
    if not os.path.exists(tf):
        raise FileNotFoundError(tf)
    name = Path(jf).stem
    stress, arm = name.split("_")[0], name.split("_")[1]
    run = json.load(open(jf))
    seed = run["summary"]["seed"]
    fd = run["summary"]["timing_audit"]["first_drive"]
    with np.load(tf) as t:
        obs, cmd, q, gc, alive = t["obs"], t["cmd"], t["q"], t["gc"], t["alive"]
        obj_w, obj_q, root_w, root_q, d_g, carried = t["obj_w"], t["obj_q"], t["root_w"], t["root_q"], t["d_g"], \
            t["carried"]
    T, N = obs.shape[:2]
    site = FK(torch.from_numpy(obs[..., :17].reshape(-1, 17)) + DEF)["site"].numpy().reshape(T, N, 3)  # pelvis frame
    for i, e in enumerate(run["episodes"]):
        tg = e["target"]
        o = e["objects"][tg]
        if o["kind"] != "cylinder" or tuple(round(v, 3) for v in o["dims"]) != TALL:
            continue
        partner = run["episodes"][i ^ 1]
        r = dict(file=name, stress=stress, arm=arm, seed=seed, env=i, layout=seed * 1000 + e["pair"]["id"],
                 success=e["success"], partner_kept=partner["success"], placed_ever=e["placed_ever"],
                 fell=e["fell"], lifted=e["lifted"], reached=e["reached"], first_lifted=e["first_lifted"],
                 first_drive=fd[i], term=e["term_step"])
        # ---------------- offline timeline (simulator truth; evaluation only) ----------------
        live = alive[:, i]
        endt = first(~live) if (~live).any() else T
        p0 = obj_w[0, i, tg]
        disp = np.linalg.norm(obj_w[:, i, tg, :2] - p0[:2], axis=-1)
        rise = obj_w[:, i, tg, 2] - p0[2]
        tl = tilt_deg(obj_q[:, i, tg])
        tl = tl - tl[0]
        r["t_reach"] = first(d_g[:endt, i] < 0.04)
        r["t_lift"] = first(carried[:endt, i])
        r["t_dist"] = first(((disp > 0.01) | (tl > 5)) & (np.arange(T) < endt))
        t_rise = first(rise[:endt] > 0.03)
        before = np.arange(T) < (t_rise if t_rise >= 0 else endt)  # strictly before the FIRST 3 cm rise (review fix)
        r["t_tip"] = first((tl > 30) & before & (np.arange(T) < endt))
        r["t_cmd"] = first(gc[:endt, i] > -0.9, max(fd[i], 0)) if fd[i] >= 0 else -1
        valid = (obs[:, i, 53] > 0.5) & live
        sd = np.linalg.norm(site[:, i] - obs[:, i, 50:53], axis=-1)
        rising = np.r_[False, gc[1:, i] > gc[:-1, i] + 1e-6]
        r["t_close"] = first(valid & rising & (gc[:, i] > -0.9) & (sd < 0.10), max(fd[i], 0)) if fd[i] >= 0 else -1
        r["t_near20"] = first(valid & (sd < 0.20), max(fd[i], 0)) if fd[i] >= 0 else -1
        # did the hand reopen between the first closing command and the first disturbance? (review check)
        if r["t_cmd"] >= 0:
            stop = r["t_dist"] if r["t_dist"] >= 0 else endt
            r["reopened"] = bool((np.diff(gc[r["t_cmd"]:stop, i]) < -1e-6).any())
        # correct track at handover (reviewer's association test, offline): estimate vs true objects at first drive
        r["track"] = "none"
        if fd[i] > 0:
            j = fd[i] - 1
            v = obs[fd[i], i, 50:53].astype(float)
            est = root_w[j, i] + quat_apply(root_q[j, i].astype(float), v)
            d = np.linalg.norm(obj_w[j, i, :2, :2] - est[:2], axis=1)
            r["track"] = "other" if (d[tg] > .08 and d[1 - tg] < .05) else \
                ("target" if (d[tg] < .05 and d[1 - tg] > .08) else "ambiguous")
        # outcome category (reviewer's order)
        if e["success"]:
            r["cat"] = "kept"
        elif e["placed_ever"]:
            r["cat"] = "placed_lost"
        elif e["fell"]:
            r["cat"] = "fall"
        elif fd[i] < 0:
            r["cat"] = "never_drove"
        elif e["first_lifted"] >= 0 and e["first_lifted"] != tg:
            r["cat"] = "wrong_first"
        elif e["lifted"]:
            r["cat"] = "lifted_not_placed"
        elif e["reached"]:
            r["cat"] = "reached_not_lifted"
        else:
            r["cat"] = "other"
        # ---------------- robot-observable features at robot-known instants ----------------
        D = r["t_close"]
        r["feat"] = {}
        if D > 0:
            for tag, k in (("near20", r["t_near20"]), ("close", D), ("close+0.2s", D + 10)):
                if k < 1 or k >= endt:
                    continue
                ob = obs[k, i]
                est, val, age = ob[50:53], ob[53], ob[54]
                rel = site[k, i] - est
                w0 = max(k - 25, 0)
                drift = np.linalg.norm(obs[w0:k + 1, i, 50:52] - est[:2], axis=-1)
                vflag = obs[w0:k + 1, i, 53] > 0.5
                sv = np.linalg.norm(site[k, i] - site[k - 1, i]) / DT
                herr = np.abs(q[k, i, HAND] - cmd[k, i, CMD_HAND]).sum()  # q and cmd are both absolute encoder space
                f = dict(rel_x=rel[0], rel_y=rel[1], rel_z=rel[2], rel_xy=float(np.linalg.norm(rel[:2])),
                         est_drift=float(drift[vflag].max()) if vflag.any() else np.nan, valid=float(val),
                         age=float(age), valid_frac=float(vflag.mean()), site_speed=float(sv),
                         hand_err=float(herr), gc=float(gc[k, i]), est_z=float(est[2]))
                r["feat"][tag] = {k_: float(v_) for k_, v_ in f.items()}
        rows.append(r)

json.dump(rows, open(f"{args.out}/rows.json", "w"))


# ---------------- analysis ----------------
def auc(score, y):  # Mann-Whitney AUC, ties averaged
    s, y = np.asarray(score, float), np.asarray(y, bool)
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    if y.all() or (~y).all():
        return np.nan
    order = s.argsort()
    rk = np.empty(len(s))
    rk[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):
        m = s == v
        rk[m] = rk[m].mean()
    n1, n0 = y.sum(), (~y).sum()
    return (rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def logreg_cv(X, y, groups, k=5, l2=1e-2, seed=0):
    """Grouped k-fold logistic regression (layouts kept together); returns out-of-fold scores."""
    X = np.nan_to_num(X.astype(np.float64))
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold = dict(zip(ug, rng.permutation(len(ug)) % k))
    f = np.array([fold[g] for g in groups])
    out = np.zeros(len(y))
    for j in range(k):
        tr, te = f != j, f == j
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xt = torch.tensor((X[tr] - mu) / sd)
        yt = torch.tensor(y[tr], dtype=torch.float64)
        w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=200)

        def clos():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt) + l2 * w.square().sum()
            loss.backward()
            return loss
        opt.step(clos)
        out[te] = (torch.tensor((X[te] - mu) / sd) @ w + b).detach().numpy()
    return out


L = []
P = lambda *a: (L.append(" ".join(str(x) for x in a)), print(*a))  # noqa: E731
P("# Step 31B.1 v3 feasibility screen (offline, repeat-0 traces of 31A2)\n")
P("No capture-time pixel features. Pooled out-of-fold thresholds below are descriptive.\n")
P(f"Tall-cylinder requests (46 x 70 mm): {len(rows)} (both hold arms; 4 stresses x 8 seeds)")
h = [r for r in rows if r["arm"] == "h"]
c = Counter(r["cat"] for r in h if not r["success"] and r["partner_kept"])
P("\n## 1. Hold arm, failed with partner kept (should match the reviewer's repeat-0 column)\n")
P("| category | n |\n|---|---|")
for k_ in ("placed_lost", "fall", "never_drove", "wrong_first", "lifted_not_placed", "reached_not_lifted", "other"):
    P(f"| {k_} | {c[k_]} |")
P(f"| total | {sum(c.values())} |")

# acquisition cohort: drove, correct track at handover, reached
coh = [r for r in rows if r["first_drive"] >= 0 and r["track"] == "target" and r["t_close"] > 0 and r["reached"]]
fail = [r for r in coh if not r["lifted"]]
succ = [r for r in coh if r["lifted"]]
P(f"\n## 2. Acquisition cohort (drove, correctly tracked at handover, grasp site reached < 4 cm, robot-known grasp instant found)\n")
P(f"{len(coh)} requests: lifted {len(succ)}, not lifted {len(fail)} "
  f"(track at handover over all drove requests: {dict(Counter(r['track'] for r in rows if r['first_drive'] >= 0))})")


def rel_t(rs, key):
    v = np.array([(r[key] - r["t_close"]) * DT for r in rs if r[key] >= 0])
    return v


P("\n### Timeline relative to the robot-known grasp instant (valid estimate, grip command rising, site < 10 cm; offline truth) [s]\n")
P("| event | group | n with event | p10 | median | p90 |\n|---|---|---|---|---|---|")
for key, lab in (("t_reach", "grasp site < 4 cm"), ("t_dist", "first disturbance (>1 cm or >5 deg)"),
                 ("t_tip", "tip > 30 deg before 3 cm rise"), ("t_lift", "scored lift")):
    for g, rs in (("not lifted", fail), ("lifted", succ)):
        v = rel_t(rs, key)
        if len(v):
            P(f"| {lab} | {g} | {len(v)}/{len(rs)} | {np.percentile(v, 10):+.2f} | {np.median(v):+.2f} | "
              f"{np.percentile(v, 90):+.2f} |")
        else:
            P(f"| {lab} | {g} | 0/{len(rs)} | | | |")

nb = sum(1 for r in fail if 0 <= r["t_dist"] < r["t_close"])
P(f"\nNot lifted, first disturbance BEFORE the grasp instant: {nb}/{len(fail)}; "
  f"lifted: {sum(1 for r in succ if 0 <= r['t_dist'] < r['t_close'])}/{len(succ)}")
P(f"Tipped > 30 deg before lift: not lifted {sum(r['t_tip'] >= 0 for r in fail)}/{len(fail)}, "
  f"lifted {sum(r['t_tip'] >= 0 for r in succ)}/{len(succ)}")

P(f"\nHand reopened between the first closing command and the first disturbance: "
  f"{sum(r.get('reopened', False) for r in coh)}/{len(coh)} (not lifted {sum(r.get('reopened', False) for r in fail)}/{len(fail)})")
cand_h = [r for r in fail if r["arm"] == "h" and r["partner_kept"] and r["cat"] == "reached_not_lifted"]
P("\n### Upper bound with a perfect predictor at the robot-known grasp instant (hold arm, partner kept)\n")
P("| reaction budget | failures with that much warning before the first disturbance |\n|---|---|")
for b in (0.1, 0.2, 0.3):
    P(f"| {int(b * 1000)} ms | {sum(1 for r in cand_h if r['t_dist'] < 0 or (r['t_dist'] - r['t_close']) * DT >= b)}/{len(cand_h)} |")

P("\n## 3. Predictability from robot-observable features (label: not lifted; grouped 5-fold by layout)\n")
FEATS = ["rel_x", "rel_y", "rel_z", "rel_xy", "est_drift", "valid_frac", "age", "site_speed", "hand_err",
         "est_z"]
res = {}
for tag in ("near20", "close", "close+0.2s"):
    rs = [r for r in coh if tag in r["feat"]]
    y = np.array([not r["lifted"] for r in rs])
    X = np.array([[r["feat"][tag][f] for f in FEATS] for r in rs])
    g = np.array([r["layout"] for r in rs])
    single = {f: auc(X[:, j], y) for j, f in enumerate(FEATS)}
    sc = logreg_cv(X, y, g)
    a = auc(sc, y)
    # bootstrap over layouts for the CV AUC
    ug = np.unique(g)
    rng = np.random.default_rng(1)
    bs = []
    idx_by = {u: np.nonzero(g == u)[0] for u in ug}
    for _ in range(1000):
        pick = np.concatenate([idx_by[u] for u in rng.choice(ug, len(ug))])
        bs.append(auc(sc[pick], y[pick]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    res[tag] = (rs, y, sc)
    best = sorted(single.items(), key=lambda kv: -abs(kv[1] - 0.5))[:4]
    P(f"- **{tag}**: n = {len(rs)} ({y.sum()} not lifted). Logistic CV AUC **{a:.3f}** [{lo:.3f}, {hi:.3f}]; "
      f"constant rule 0.5. Strongest single features (AUC): " + ", ".join(f"{f} {v:.2f}" for f, v in best))

P("\n## 4. Feasibility count (hold arm, failed tall cylinder with partner kept, reached-not-lifted, correct track)\n")
P("A failure counts as *catchable* if the out-of-fold score at the decision instant exceeds the threshold that flags "
  "approximately X% of lifted requests, AND its first true disturbance comes at least the reaction budget after the "
  "decision instant (or never occurs before lift failure). Successes flagged = possible damage from intervening.\n")
P("| decision | target false-alarm rate on lifted | budget [s] | catchable / candidates | lifted flagged |")
P("|---|---|---|---|---|")
cand_all = [r for r in rows if r["arm"] == "h" and not r["success"] and r["partner_kept"] and
            r["cat"] == "reached_not_lifted"]
summary = {}
for tag in ("near20", "close"):
    rs, y, sc = res[tag]
    key = {(r["file"], r["env"]): s for r, s in zip(rs, sc)}
    s_l = np.array([s for r, s in zip(rs, sc) if r["lifted"]])
    tkey = "t_near20" if tag == "near20" else "t_close"
    for fa in (0.05, 0.10, 0.20):
        thr = np.quantile(s_l, 1 - fa)
        for b in LAT:
            n = 0
            for r in cand_all:
                k_ = (r["file"], r["env"])
                if k_ not in key or key[k_] <= thr:
                    continue
                dec = r[tkey]
                if r["t_dist"] < 0 or (r["t_dist"] - dec) * DT >= b:
                    n += 1
            P(f"| {tag} | {int(fa * 100)}% | {b:.2f} | {n} / {len(cand_all)} | {int((s_l > thr).sum())}/{len(s_l)} |")
            summary[f"{tag}|{fa}|{b}"] = n
P(f"\nCandidates not in the acquisition cohort (wrong/ambiguous track or no closure command): "
  f"{sum(1 for r in cand_all if (r['file'], r['env']) not in {(x['file'], x['env']) for x in coh})}/{len(cand_all)}")
P("\nReviewer's illustrative bar: >= 31 repairable pairs per 1,024 for +3 pp (with zero regressions).")
open(f"{args.out}/report.md", "w").write("\n".join(L) + "\n")
json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=1)
print(f"\nwritten {args.out}/report.md")
