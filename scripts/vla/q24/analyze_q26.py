"""Step 26 analysis: outcome, sensor, policy and closed-loop reproducibility of the frozen always-act system.

Runs: output/vla/q26/{layout}_{seed}_g{gpu}_r{rep}.json + _trace.npz (scene_look.py --trace). A "cell" is (layout, seed):
6 replicate runs (2 GPUs x 3 repeats) of the same 64 scenes. Simulator state in the traces is used here for diagnosis only.
Writes output/vla/q26/report.md and rows.json.
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[3] / "output/vla/q26"
LAYOUTS, SEEDS, GPUS, REPS = ("edge", "fixed"), (10400, 10401, 10402, 10403), (0, 1), (0, 1, 2)
RUNS = [(g, r) for g in GPUS for r in REPS]
# obs blocks (deploy_spec observation.order): joint_pos 17, joint_vel 17, imu 6, last_action 10, objects 13
CUBE, PLATE = slice(50, 53), slice(55, 58)
THR = dict(q=1e-3, cmd=1e-3, act=1e-2, cube_in=5e-3, obj_w=5e-3, gc=0.05)


def binom_two_sided(k, n):
  if n == 0:
    return 1.0
  k = min(k, n - k)
  return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def category(e):
  if e["success"]:
    return "kept"
  if e["placed_ever"]:
    return "lost"
  if e["fell"]:
    return "fell"
  if e["first_lifted"] >= 0 and e["first_lifted"] != e["target"]:
    return "wrong_first"
  if e["lifted"]:
    return "lifted_not_placed"
  return "reached_not_lifted" if e["reached"] else "not_reached"


def first(mask):  # mask [T, N] -> first index per env, -1 if never
  any_ = mask.any(0)
  return np.where(any_, mask.argmax(0), -1)


def load(lay, seed, g, r):
  tag = f"{lay}_{seed}_g{g}_r{r}"
  j = json.loads((R / f"{tag}.json").read_text())
  z = dict(np.load(R / f"{tag}_trace.npz"))
  return j, z


def main():
  missing = [f"{l}_{s}_g{g}_r{r}" for l in LAYOUTS for s in SEEDS for g, r in RUNS
             if not (R / f"{l}_{s}_g{g}_r{r}_trace.npz").exists()]
  if missing:
    print("missing", missing)
  rows, cells = [], {}
  for lay in LAYOUTS:
    for seed in SEEDS:
      runs = {}
      for g, r in RUNS:
        try:
          runs[(g, r)] = load(lay, seed, g, r)
        except FileNotFoundError:
          pass
      if len(runs) < 2:
        continue
      keys = sorted(runs)
      j0 = runs[keys[0]][0]
      # same scenes in every replicate (CPU-seeded generation)
      sc = lambda j: [json.dumps([e["instruction"], e["target"], e["pos"], [o["dims"] for o in e["objects"]]])  # noqa: E731
                      for e in j["episodes"]]
      same_scene = all(sc(runs[k][0]) == sc(j0) for k in keys)
      out = {k: np.array([category(e) for e in runs[k][0]["episodes"]]) for k in keys}
      kept = {k: out[k] == "kept" for k in keys}
      dec = {k: [(d or {}).get("index") for d in runs[k][0]["summary"]["decisions"]] for k in keys}
      dec_scores = {k: [None if d is None else tuple(np.round(d["scores"], 6)) for d in runs[k][0]["summary"]["decisions"]]
                    for k in keys}
      cell = dict(layout=lay, seed=seed, same_scene=same_scene, n_runs=len(keys),
                  kept={f"g{g}r{r}": int(kept[(g, r)].sum()) for g, r in keys},
                  categories={f"g{g}r{r}": {c: int((out[(g, r)] == c).sum()) for c in sorted(set(out[(g, r)]))}
                              for g, r in keys},
                  decisions_identical_to_first={f"g{g}r{r}": int(sum(a == b for a, b in zip(dec[(g, r)], dec[keys[0]])))
                                                for g, r in keys},
                  scores_identical_to_first={f"g{g}r{r}": int(sum(a == b for a, b in zip(dec_scores[(g, r)], dec_scores[keys[0]])))
                                             for g, r in keys})
      pairs = []
      for ka, kb in itertools.combinations(keys, 2):
        ja, za = runs[ka]
        jb, zb = runs[kb]
        T = min(len(za["q"]), len(zb["q"]))
        kind = "within" if ka[0] == kb[0] else "across"
        p = dict(a=f"g{ka[0]}r{ka[1]}", b=f"g{kb[0]}r{kb[1]}", kind=kind,
                 kept_discord=int((kept[ka] != kept[kb]).sum()), cat_discord=int((out[ka] != out[kb]).sum()),
                 decision_discord=int(sum(a != b for a, b in zip(dec[ka], dec[kb]))))
        # closed loop: first divergence per env and channel, exact (any bit) and significant (threshold)
        dif = lambda x: np.abs(za[x][:T].astype(np.float64) - zb[x][:T].astype(np.float64))  # noqa: E731
        q_d, c_d, a_d = dif("q").max(-1), dif("cmd").max(-1), dif("act").max(-1)
        o_d = dif("obj_w").reshape(T, za["obj_w"].shape[1], -1).max(-1)
        r_d = dif("root_w").max(-1)
        cube_in = np.abs(za["obs"][:T, :, CUBE].astype(np.float64) - zb["obs"][:T, :, CUBE]).max(-1)
        obs_d = dif("obs").max(-1)
        fd = {
          "q_exact": first(q_d > 0), "q_sig": first(q_d > THR["q"]),
          "cmd_exact": first(c_d > 0), "cmd_sig": first(c_d > THR["cmd"]),
          "act_exact": first(a_d > 0), "act_sig": first(a_d > THR["act"]),
          "obs_exact": first(obs_d > 0),
          "cube_in_sig": first(cube_in > THR["cube_in"]),
          "objw_exact": first(o_d > 0), "objw_sig": first(o_d > THR["obj_w"]),
          "root_exact": first(r_d > 0),
          "gc_sig": first(dif("gc") > THR["gc"]),
          "carried_flip": first(za["carried"][:T] != zb["carried"][:T]),
          "locked_flip": first(za["locked"][:T] != zb["locked"][:T]),
        }
        for nm, sl in (("joint_pos", slice(0, 17)), ("joint_vel", slice(17, 34)), ("imu", slice(34, 40)),
                       ("last_act", slice(40, 50)), ("objects", slice(50, 63))):
          fd["obsblk_" + nm] = first(np.abs(za["obs"][:T, :, sl].astype(np.float64) - zb["obs"][:T, :, sl]).max(-1) > 0)
        cs = np.asarray(za["cap_step"])
        Tc = min(len(za["cap_step"]), len(zb["cap_step"]))
        for ch in ("h_rgb", "h_depth", "h_rgb_n", "h_depth_n"):
          m = za["cap_" + ch][:Tc] != zb["cap_" + ch][:Tc]
          f_ = first(m)
          fd[ch] = np.where(f_ >= 0, cs[np.maximum(f_, 0)], -1)
        est = np.abs(za["cap_obj_est"][:Tc].astype(np.float64) - zb["cap_obj_est"][:Tc]).max(-1)
        ok_flip = za["cap_obj_ok"][:Tc] != zb["cap_obj_ok"][:Tc]
        sig = ((est > THR["cube_in"]) & za["cap_obj_ok"][:Tc] & zb["cap_obj_ok"][:Tc]) | ok_flip
        f_ = first(sig)
        fd["cam_est_sig"] = np.where(f_ >= 0, cs[np.maximum(f_, 0)], -1)
        # sensor test: camera bytes differ while the simulated state they render is still bit-identical.
        # The capture at step t renders the state after step t-1 (q[t], obj_w[t-1], root_w[t-1]).
        state_same = np.ones((Tc, q_d.shape[1]), bool)
        for i_, t in enumerate(cs[:Tc]):
          state_same[i_] = (q_d[t] == 0) & ((o_d[t - 1] == 0) & (r_d[t - 1] == 0) if t > 0 else True)
        rgb_diff = za["cap_h_rgb"][:Tc] != zb["cap_h_rgb"][:Tc]
        dep_diff = za["cap_h_depth"][:Tc] != zb["cap_h_depth"][:Tc]
        p["sensor_frames_state_identical"] = int(state_same.sum())
        p["sensor_rgb_diff_given_state_identical"] = int((rgb_diff & state_same).sum())
        p["sensor_depth_diff_given_state_identical"] = int((dep_diff & state_same).sum())
        p["frame0_rgb_equal"] = int((~rgb_diff[0]).sum())
        p["frame0_depth_equal"] = int((~dep_diff[0]).sum())
        d0 = np.abs(za["rgb0"].astype(np.int16) - zb["rgb0"])
        p["frame0_rgb_maxdiff"] = int(d0.max())
        p["frame0_rgb_px_differ"] = float((d0.max(-1) > 0).mean())
        p["frame0_mask_px_equal"] = int((za["cap_px_obj"][0] == zb["cap_px_obj"][0]).sum())
        both = za["cap_obj_ok"][0] & zb["cap_obj_ok"][0]
        e0 = np.abs(za["cap_obj_est"][0].astype(np.float64) - zb["cap_obj_est"][0]).max(-1)[both]
        p["frame0_est_maxdiff_m"] = float(e0.max()) if len(e0) else 0.0
        p["frame0_est_equal"] = int((e0 == 0).sum())
        p["frame0_est_both_ok"] = int(both.sum())
        hs = min(len(za["sel_h_high"]), len(zb["sel_h_high"]))
        p["selector_frames_equal"] = int((za["sel_h_high"][:hs] == zb["sel_h_high"][:hs]).sum()) if hs else 0
        p["selector_frames_total"] = int(za["sel_h_high"][:hs].size) if hs else 0
        # policy test inside the loop: identical observation rows -> identical action?
        same_obs = (obs_d == 0)
        p["policy_obs_identical_steps"] = int(same_obs.sum())
        p["policy_act_diff_given_obs_identical"] = int(((a_d > 0) & same_obs).sum())
        p["rng_identical_steps"] = int((za["rng"][:T] == zb["rng"][:T]).all(-1).sum())
        p["T"] = int(T)
        p["first"] = {k_: v.tolist() for k_, v in fd.items()}
        p["kept_a"], p["kept_b"] = kept[ka].tolist(), kept[kb].tolist()
        pairs.append(p)
      cell["pairs"] = pairs
      cells[(lay, seed)] = cell
      rows.append(cell)
      print(lay, seed, cell["kept"], flush=True)
  (R / "rows.json").write_text(json.dumps(rows))
  report(rows)


def med(x):
  x = np.asarray([v for v in x if v >= 0])
  return (f"{np.median(x) * 0.02:.2f} s" if len(x) else "never"), len(x)


def report(rows):
  L = ["# Step 26: reproducibility audit (frozen always-act system)", "",
       "Frozen config: learned selector, look none, noise, matched_size, pair/shape, hand_rate_limit, v17b5400. "
       "Seeds 10400-10403 x layouts edge/fixed x 3 repeats on each of 2 GPUs (identical job order). "
       "Provenance: output/vla/q26/provenance.json. Times are policy steps x 0.02 s.", ""]
  # 1 outcomes
  L += ["## 1. Outcomes (placed and kept, of 64 per run)", "", "| layout | seed | g0r0 | g0r1 | g0r2 | g1r0 | g1r1 | g1r2 | same scenes |",
        "|---|---|---|---|---|---|---|---|---|"]
  tot = {f"g{g}r{r}": 0 for g, r in RUNS}
  for c in rows:
    L.append(f"| {c['layout']} | {c['seed']} | " + " | ".join(str(c["kept"].get(f"g{g}r{r}", "-")) for g, r in RUNS)
             + f" | {c['same_scene']} |")
    for k_, v in c["kept"].items():
      tot[k_] += v
  L.append("| all | | " + " | ".join(str(tot[f"g{g}r{r}"]) for g, r in RUNS) + " | |")
  g0 = sum(tot[f"g0r{r}"] for r in REPS)
  g1 = sum(tot[f"g1r{r}"] for r in REPS)
  # paired GPU test: g0 r_k vs g1 r_k, env by env
  b = c_ = 0
  for c in rows:
    for p in c["pairs"]:
      if p["kind"] == "across" and p["a"][-1] == p["b"][-1]:
        ka, kb = np.array(p["kept_a"]), np.array(p["kept_b"])
        b += int((ka & ~kb).sum())
        c_ += int((~ka & kb).sum())
  n_ep = 64 * len(rows)
  L += ["", f"GPU0 total {g0}/{3 * n_ep}, GPU1 total {g1}/{3 * n_ep}. Paired (same seed/layout/repeat, env by env): "
        f"GPU0-only kept {b}, GPU1-only kept {c_}, exact binomial p = {binom_two_sided(b, b + c_):.3g}.", ""]
  for kind in ("within", "across"):
    ps = [p for c in rows for p in c["pairs"] if p["kind"] == kind]
    if not ps:
      continue
    kd = np.array([p["kept_discord"] for p in ps]) / 64
    cd = np.array([p["cat_discord"] for p in ps]) / 64
    L.append(f"- {kind}-GPU run pairs ({len(ps)}): placed-and-kept differs on {kd.mean():.1%} of episodes "
             f"(range {kd.min():.1%}-{kd.max():.1%}); outcome category differs on {cd.mean():.1%}.")
  # per-episode stability across all 6 runs
  stab = {"always": 0, "never": 0, "mixed": 0}
  for c in rows:
    first_pairs = [p for p in c["pairs"]]
    runs = {}
    for p in first_pairs:
      runs[p["a"]] = np.array(p["kept_a"])
      runs[p["b"]] = np.array(p["kept_b"])
    m = np.stack(list(runs.values()))
    stab["always"] += int(m.all(0).sum())
    stab["never"] += int((~m).all(0).sum())
    stab["mixed"] += int((m.any(0) & ~m.all(0)).sum())
  L += [f"- Episodes (same scene, 6 runs): always kept {stab['always']}, never kept {stab['never']}, "
        f"mixed {stab['mixed']} of {n_ep}.", ""]
  # detectable effect for paired tests at this replicate noise
  ps = [p for c in rows for p in c["pairs"]]
  d = float(np.mean([p["kept_discord"] for p in ps])) / 64 if ps else 0.0
  L += [f"Detectable effect (paired exact binomial, alpha 0.05, power 0.8) given replicate discordance d = {d:.1%}:"]
  rng = np.random.default_rng(0)
  for n in (256, 512, 1024):
    found = None
    for delta in np.arange(0.01, 0.31, 0.01):
      hits = 0
      for _ in range(400):
        bb = rng.binomial(n, d / 2 + delta)
        cc = rng.binomial(n, d / 2)
        hits += binom_two_sided(min(bb, cc), bb + cc) < 0.05
      if hits / 400 >= 0.8:
        found = delta
        break
    L.append(f"- n = {n} paired episodes: about {found * 100:.0f} percentage points" if found else f"- n = {n}: > 30 pp")
  L.append("")
  # 2 sensor
  L += ["## 2. Sensor reproducibility", ""]
  for kind in ("within", "across"):
    ps = [p for c in rows for p in c["pairs"] if p["kind"] == kind]
    if not ps:
      continue
    f0r = sum(p["frame0_rgb_equal"] for p in ps)
    f0d = sum(p["frame0_depth_equal"] for p in ps)
    si = sum(p["sensor_frames_state_identical"] for p in ps)
    sr = sum(p["sensor_rgb_diff_given_state_identical"] for p in ps)
    sd = sum(p["sensor_depth_diff_given_state_identical"] for p in ps)
    se = sum(p["selector_frames_equal"] for p in ps)
    st = sum(p["selector_frames_total"] for p in ps)
    dd = sum(p["decision_discord"] for p in ps)
    L.append(f"- {kind}-GPU frame 0 (clean head RGB, before noise): max pixel difference {max(p['frame0_rgb_maxdiff'] for p in ps)} "
             f"(0-255), pixels differing {np.mean([p['frame0_rgb_px_differ'] for p in ps]):.2%}; colour-mask pixel counts equal "
             f"{sum(p['frame0_mask_px_equal'] for p in ps)}/{64 * len(ps)}; cube estimates bit-equal "
             f"{sum(p['frame0_est_equal'] for p in ps)}/{sum(p['frame0_est_both_ok'] for p in ps)}, max difference "
             f"{1000 * max(p['frame0_est_maxdiff_m'] for p in ps):.2f} mm.")
    L.append(f"- {kind}-GPU ({len(ps)} pairs): frame-0 head RGB identical {f0r}/{64 * len(ps)}, depth {f0d}/{64 * len(ps)}; "
             f"selector images identical {se}/{st}; selector decisions differ {dd}/{64 * len(ps)}; "
             f"frames rendered from a bit-identical state: {si}, of which RGB differs {sr}, depth differs {sd}.")
  L.append("")
  # 3 policy
  L += ["## 3. Policy reproducibility (inside the loop)", ""]
  for kind in ("within", "across"):
    ps = [p for c in rows for p in c["pairs"] if p["kind"] == kind]
    if not ps:
      continue
    L.append(f"- {kind}-GPU: env-steps with bit-identical observations {sum(p['policy_obs_identical_steps'] for p in ps)}, "
             f"of which the action differs {sum(p['policy_act_diff_given_obs_identical'] for p in ps)}; "
             f"steps with identical CUDA RNG state {sum(p['rng_identical_steps'] for p in ps)}/{sum(p['T'] for p in ps)}.")
  L += ["- Offline replay (recorded observations -> policy on GPU0, GPU1, CPU): see policy_replay.md.", ""]
  # 4 closed loop
  L += ["## 4. Closed loop: first divergence (median over episodes that diverge; count of episodes diverging)", "",
        "| channel | within-GPU | across-GPU |", "|---|---|---|"]
  chans = ["q_exact", "objw_exact", "root_exact", "h_rgb", "h_depth", "obs_exact", "act_exact", "cmd_exact",
           "q_sig", "cmd_sig", "act_sig", "cube_in_sig", "cam_est_sig", "objw_sig", "gc_sig", "carried_flip", "locked_flip"]
  for ch in chans:
    cells_ = []
    for kind in ("within", "across"):
      v = [x for c in rows for p in c["pairs"] if p["kind"] == kind for x in p["first"][ch]]
      m_, n_ = med(v)
      cells_.append(f"{m_} ({n_}/{len(v)})")
    L.append(f"| {ch} | " + " | ".join(cells_) + " |")
  # does physics diverge while every command so far was bit-identical?  q[t] reflects commands up to t-1;
  # obj_w[t] / root_w[t] are recorded after step t's physics (commands up to t).
  for kind in ("within", "across"):
    ps = [p for c in rows for p in c["pairs"] if p["kind"] == kind]
    if not ps:
      continue
    n = phys = 0
    blk = {}
    for p in ps:
      f = p["first"]
      for i in range(64):
        ce = f["cmd_exact"][i] if f["cmd_exact"][i] >= 0 else 10 ** 9
        qe = f["q_exact"][i] if f["q_exact"][i] >= 0 else 10 ** 9
        oe = min(x if x >= 0 else 10 ** 9 for x in (f["objw_exact"][i], f["root_exact"][i]))
        n += 1
        phys += (qe <= ce) or (oe < ce)
        ts = {b: f["obsblk_" + b][i] for b in ("joint_pos", "joint_vel", "imu", "last_act", "objects") if f["obsblk_" + b][i] >= 0}
        if ts:
          m = min(ts.values())
          for b in ts:
            if ts[b] == m:
              blk[b] = blk.get(b, 0) + 1
    L.append(f"- {kind}-GPU: physics state diverged while all commands so far were bit-identical in {phys}/{n} episodes; "
             "first observation block to differ: " + ", ".join(f"{k} {v}" for k, v in sorted(blk.items(), key=lambda x: -x[1])) + ".")
  L.append("")
  # which significant channel first, and divergence vs outcome
  L += ["", "Significant thresholds: encoders/commands 1 mrad, action 0.01, camera/tracker cube estimate 5 mm, "
        "true object 5 mm, gripper command 0.05.", ""]
  order = {}
  dis_t, con_t = [], []
  sig_ch = ["q_sig", "cmd_sig", "act_sig", "cube_in_sig", "cam_est_sig", "objw_sig", "gc_sig", "carried_flip"]
  for c in rows:
    for p in c["pairs"]:
      ka, kb = np.array(p["kept_a"]), np.array(p["kept_b"])
      for i in range(64):
        ts = {ch: p["first"][ch][i] for ch in sig_ch if p["first"][ch][i] >= 0}
        if ts:
          tmin = min(ts.values())
          for ch in ts:
            if ts[ch] == tmin:
              order[ch] = order.get(ch, 0) + 1
        t_any = min(ts.values()) if ts else -1
        (dis_t if ka[i] != kb[i] else con_t).append(t_any)
  L.append("First significant channel (ties counted for each): " + ", ".join(f"{k} {v}" for k, v in
                                                                         sorted(order.items(), key=lambda x: -x[1])))
  m1, n1 = med(dis_t)
  m2, n2 = med(con_t)
  L += [f"- Episodes whose outcome differs between the two runs: {n1}/{len(dis_t)} diverge significantly, median first at {m1}.",
        f"- Episodes with the same outcome: {n2}/{len(con_t)} diverge significantly, median first at {m2}.", ""]
  (R / "report.md").write_text("\n".join(L) + "\n")
  print("\n".join(L))


if __name__ == "__main__":
  if len(sys.argv) > 1 and sys.argv[1] == "--report":
    report(json.loads((R / "rows.json").read_text()))
  else:
    main()
