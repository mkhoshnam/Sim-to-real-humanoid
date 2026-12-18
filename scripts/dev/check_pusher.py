"""v13 diagnostic: moving-cube episodes in MuJoCo at a fixed push stage.

Reports how far the cube was really moved, how often it tipped, how the camera velocity estimate compares with the
true cube velocity (diagnostic only; sim truth is read here, never by the policy), and the policy's success.
Optionally saves a few head-camera frames during pushes (pusher visible?).

  uv run python scripts/dev/check_pusher.py --run <run> --checkpoint model_N.pt --level 2 [--num_envs 128]
         [--frames output/dev/pusher] [--seed 1] [--out result.json]

--seed fixes layouts, colours and noise (paired comparisons; GPU runs are not bit-repeatable: pool seeds). --withdraw
0.5 = v16 world (the pusher stays visible while it pulls back). The last line printed is "RESULT {json}" (also written to --out).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import quat_apply_inverse

from g1pp.tasks.pick_place.env_cfg import make_env_cfg
from g1pp.tasks.pick_place.mdp import quantities
from g1pp.tasks.pick_place.mdp.pusher import push_state
from g1pp.tasks.pick_place.rl_cfg import runner_cfg_for_checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--level", type=int, default=2)
ap.add_argument("--num_envs", type=int, default=128)
ap.add_argument("--p_static", type=float, default=0.0)
ap.add_argument("--frames", default=None)
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--withdraw", type=float, default=0.0, help="pusher withdraw time after a push (v16 world; 0 = v13)")
ap.add_argument("--clean", action="store_true", help="no actor sensor noise (encoders, IMU, camera model), like Isaac without --noise")
a = ap.parse_args()
if a.seed is not None:
  torch.manual_seed(a.seed)

cfg = make_env_cfg(num_envs=a.num_envs, push_level=a.level, p_static=a.p_static)
if a.seed is not None:
  cfg.seed = a.seed
cfg.events.pop("push")
if a.clean:
  cfg.observations["actor"].enable_corruption = False
  for t in ("objects", "imu"):
    cfg.observations["actor"].terms[t].params["add_noise"] = False
cfg.events["reset_pusher"].params["withdraw_s"] = a.withdraw
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)
runner = MjlabOnPolicyRunner(venv, asdict(runner_cfg_for_checkpoint(str(Path(a.run) / a.checkpoint))), device="cuda:0")
runner.load(str(Path(a.run) / a.checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
om = env.observation_manager
perc = dict(zip(om._group_obs_term_names["actor"], om._group_obs_term_cfgs["actor"]))["objects"].func
ps = push_state(env)
W = ps["world"]

N, T = env.num_envs, int(env.max_episode_length)
obs = venv.get_observations()
alive = torch.ones(N, dtype=torch.bool, device=env.device)
succ = torch.zeros(N, dtype=torch.bool, device=env.device)
fell = torch.zeros(N, dtype=torch.bool, device=env.device)
tipped = torch.zeros(N, dtype=torch.bool, device=env.device)
grasp_ever = torch.zeros(N, dtype=torch.bool, device=env.device)
lift_ever = torch.zeros(N, dtype=torch.bool, device=env.device)
plate_moved = torch.zeros(N, device=env.device)
start_xy = None
moved = torch.zeros(N, device=env.device)
pushing_steps = 0
v_true, v_est = [], []
saved = 0
rb = env.scene["robot"].data
was_active = torch.zeros(N, dtype=torch.bool, device=env.device)
p_start = torch.zeros(N, 2, device=env.device)
tgt_d = torch.zeros(N, device=env.device)
push_disp, push_tip, push_err, push_tgt = [], [], [], []
pos_err_push, pos_err_static = [], []
# hand clearance to the pusher capsule (a person's hand / stick) during pushes: right hand + wrist body origins
hand_bids = [i for i, n in enumerate(env.scene["robot"].body_names) if n.startswith("right_hand") or n == "right_wrist_yaw_link"]
min_clear = torch.full((N,), 9.0, device=env.device)
# failure breakdown (evaluation only; sim truth): trackers per episode
seen_ever = torch.zeros(N, dtype=torch.bool, device=env.device)  # the robot's own camera estimate was valid at least once
seen_start = torch.zeros(N, dtype=torch.bool, device=env.device)
min_dg = torch.full((N,), 9.0, device=env.device)
plate_ever = torch.zeros(N, dtype=torch.bool, device=env.device)  # carried onto the plate (any position)
centre_ever = torch.zeros(N, dtype=torch.bool, device=env.device)  # on the plate within the success radius
dropped = torch.zeros(N, dtype=torch.bool, device=env.device)
succ_end = torch.zeros(N, dtype=torch.bool, device=env.device)  # still a success at the last step (object stays placed)


def seg_dist(p, a, b):
  ab = b - a
  t = (((p - a) * ab).sum(-1) / ab.square().sum(-1).clamp(min=1e-9)).clamp(0.0, 1.0)
  return torch.norm(p - (a + t[..., None] * ab), dim=-1)
for t in range(T - 1):
  with torch.no_grad():
    obs, _, dones, _ = venv.step(policy(obs))
  q = quantities(env)
  if start_xy is None:
    start_xy = q.cube_w[:, :2].clone()
  d = torch.norm(q.cube_w[:, :2] - start_xy, dim=-1)
  pre_grasp = alive & ~env._g1pp_state["carried"]
  moved = torch.where(pre_grasp, torch.maximum(moved, d), moved)
  up = env.scene["cube"].data.root_link_quat_w
  # tipped: cube's z axis no longer near one of the box axes being vertical (|cos| of all axes < 0.95)
  rot = torch.stack([quat_apply_inverse(up, torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(N, 3))], 0)[0]
  tipped |= pre_grasp & (rot.abs().amax(-1) < 0.95)
  plate_moved = torch.maximum(plate_moved, q.plate_shift * alive.float())
  act = W.active & alive
  zc = quat_apply_inverse(up, torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(N, 3)).abs().amax(-1)
  started = act & ~was_active
  p_start = torch.where(started[:, None], q.cube_w[:, :2], p_start)
  tgt_d = torch.where(started, torch.norm(W.target - q.cube_w[:, :2], dim=-1), tgt_d)
  ended = was_active & (~W.active | ~alive)
  if ended.any():
    push_disp.append(torch.norm(q.cube_w[ended, :2] - p_start[ended], dim=-1).cpu())
    push_tgt.append(tgt_d[ended].cpu())
    push_tip.append((zc[ended] < 0.95).cpu())
  was_active = act.clone()
  cube_p = quat_apply_inverse(rb.root_link_quat_w, q.cube_w - rb.root_link_pos_w)
  est_ok = perc.cube_tr.valid & alive & ~env._g1pp_state["carried"]
  e_pos = torch.norm(perc.cube_tr.est - cube_p, dim=-1)
  pos_err_push.append(e_pos[est_ok & act].cpu())
  pos_err_static.append(e_pos[est_ok & ~act & (torch.norm(q.cube_vel_w, dim=-1) < 0.01)].cpu())
  vis = W.visible & alive  # pushing or withdrawing
  if vis.any() and getattr(W, "seg_a", None) is not None:
    hp = rb.body_link_pos_w[:, hand_bids]  # [N, B, 3]
    dmin = seg_dist(hp, W.seg_a[:, None], W.seg_b[:, None]).amin(-1) - W.pusher_radius
    min_clear = torch.where(vis, torch.minimum(min_clear, dmin), min_clear)
  if act.any():
    pushing_steps += int(act.sum())
    vt = quat_apply_inverse(rb.root_link_quat_w, q.cube_vel_w)[act]
    v_true.append(vt.cpu())
    v_est.append(perc.cube_tr.vel[act].cpu())
    if a.frames and saved < 6 and t % 10 == 0:
      import imageio

      e = int(act.nonzero()[0])
      Path(a.frames).mkdir(parents=True, exist_ok=True)
      img = perc.debug["rgb"][e].clamp(0, 255).byte().cpu().numpy()
      m = perc.debug["mask_cube"][e].cpu().numpy()
      import numpy as np

      big = np.concatenate([img, np.repeat((m * 255).astype(np.uint8)[..., None], 3, -1)], 1)
      big = big.repeat(4, 0).repeat(4, 1)
      imageio.imwrite(f"{a.frames}/push_L{a.level}_{saved}.png", big)
      saved += 1
  succ |= alive & q.success
  seen_ever |= alive & perc.cube_tr.valid
  if t == 10:
    seen_start = seen_ever.clone()
  min_dg = torch.where(alive, torch.minimum(min_dg, q.d_grasp_cube), min_dg)
  plate_ever |= alive & q.on_plate
  centre_ever |= alive & q.on_plate & (q.d_cube_plate_xy < q.place_tol)
  dropped |= alive & env.termination_manager.get_term("cube_dropped")
  if t == T - 2:  # last step of the loop (before the time-out reset)
    succ_end = alive & q.success
  grasp_ever |= alive & q.grasped
  lift_ever |= alive & env._g1pp_state["carried"]
  fell |= alive & env.termination_manager.get_term("robot_fell")
  alive &= ~dones.bool()

pushed = W.n_moves > 0
if push_disp:
  pd, pt, ptip = torch.cat(push_disp), torch.cat(push_tgt), torch.cat(push_tip)
  print(f"pushes {len(pd)}: commanded distance p50 {float(pt.median()) * 100:.1f} cm, achieved p50/p90 "
        f"{float(pd.median()) * 100:.1f}/{float(pd.quantile(0.9)) * 100:.1f} cm, tipped by the push {float(ptip.float().mean()):.3f}")
  ep, es = torch.cat(pos_err_push), torch.cat(pos_err_static)
  print(f"cube position estimate error (valid, not carried): pushing p50/p90 {float(ep.median()) * 100:.1f}/"
        f"{float(ep.quantile(0.9)) * 100:.1f} cm (n={len(ep)}); cube at rest {float(es.median()) * 100:.1f}/"
        f"{float(es.quantile(0.9)) * 100:.1f} cm")
  vt, ve = torch.cat(v_true), torch.cat(v_est)
  err = torch.norm(vt[:, :2] - ve[:, :2], dim=-1)
  spd = torch.norm(vt[:, :2], dim=-1)
  pushed = W.n_moves > 0
  print(f"level {a.level}: episodes pushed {float(pushed.float().mean()):.2f}, moves/episode "
        f"{float(W.n_moves.mean()):.2f}; cube displacement before grasp p50/p90 "
        f"{float(moved[pushed].median()) * 100:.1f}/{float(moved[pushed].quantile(0.9)) * 100:.1f} cm; tipped "
        f"{float(tipped.float().mean()):.3f}; plate shift max p90 {float(plate_moved.quantile(0.9)) * 100:.1f} cm")
  print(f"  while pushing ({pushing_steps} env-steps): true speed p50/p90 {float(spd.median()):.3f}/"
        f"{float(spd.quantile(0.9)):.3f} m/s; camera velocity error p50/p90 {float(err.median()):.3f}/"
        f"{float(err.quantile(0.9)):.3f} m/s; corr x {float(torch.corrcoef(torch.stack([vt[:, 0], ve[:, 0]]))[0, 1]):.2f}"
        f" y {float(torch.corrcoef(torch.stack([vt[:, 1], ve[:, 1]]))[0, 1]):.2f}; |est| p50 {float(torch.norm(ve[:, :2], dim=-1).median()):.3f}")
print(f"  success {float(succ.float().mean()):.3f} (pushed {float(succ[pushed].float().mean()) if pushed.any() else float('nan'):.3f},"
      f" not pushed {float(succ[~pushed].float().mean()) if (~pushed).any() else float('nan'):.3f}), fell {float(fell.float().mean()):.3f}")
import json  # noqa: E402

pm = W.n_moves > 0
if pm.any():
  mc = min_clear[pm]
  print(f"hand-pusher clearance during pushes (body origins, nominal capsule): p10/p50 {float(mc.quantile(0.1)) * 100:.1f}/"
        f"{float(mc.median()) * 100:.1f} cm; episodes < 3 cm {float((mc < 0.03).float().mean()):.3f}, < 0 {float((mc < 0).float().mean()):.3f}")
res = {"checkpoint": str(Path(a.run) / a.checkpoint), "level": a.level, "seed": a.seed,
       "num_envs": N, "success": float(succ.float().mean()), "fell": float(fell.float().mean()),
       "grasped": float(grasp_ever.float().mean()), "lifted": float(lift_ever.float().mean()),
       "pushed": float(pushed.float().mean()),
       "hand_pusher_clear_lt3cm": float((min_clear[pm] < 0.03).float().mean()) if pm.any() else None}
# first failing stage of every failed episode (mutually exclusive, pipeline order)
fail = ~succ
cats = {"fell": fell, "object_off_table": dropped & ~fell, "never_seen": ~seen_ever, "not_reached": min_dg >= 0.04,
        "not_lifted": ~lift_ever, "lost_in_carry": ~plate_ever, "placed_off_centre": ~centre_ever,
        "not_released": torch.ones_like(succ)}
left, brk = fail.clone(), {}
for k_, m_ in cats.items():
  hit = left & m_
  brk[k_] = float(hit.float().mean())
  left &= ~hit
res["success_at_end"] = float(succ_end.float().mean())
res["failure_breakdown"] = brk  # fractions of all episodes; they sum to 1 - success
res["seen_at_start"] = float(seen_start.float().mean())
res["success_if_seen_at_start"] = float(succ[seen_start].float().mean()) if seen_start.any() else None
res["success_if_not_seen_at_start"] = float(succ[~seen_start].float().mean()) if (~seen_start).any() else None
print("failures (% of episodes): " + ", ".join(f"{k_} {v * 100:.1f}" for k_, v in brk.items()))
print("RESULT " + json.dumps(res))
if a.out:
  Path(a.out).parent.mkdir(parents=True, exist_ok=True)
  Path(a.out).write_text(json.dumps(res, indent=2))
