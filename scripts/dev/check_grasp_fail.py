"""Why do grasps fail to lift? (diagnostic; reads simulator state for analysis only, never the actor)

Runs one episode per env (v15 world, fixed push level) and compares the "not lifted" episodes (hand reached the
object, never carried it, no fall / drop / success) with successful ones:
  * close attempts (commanded synergy crossing 50%), how long the hand stays closed near the object;
  * contacts while closed near the object: thumb / index+middle / palm / pinch (= `grasped`);
  * object pushed away by the hand (xy displacement while the hand is near, before any carry) and tipped (tilt);
  * hand pose at the first close: object centre in the grasp-site frame (wrist axes), height of the site above the
    object centre;
  * the robot's own camera estimate error at the first close (a perception-driven miss closes at the wrong spot);
  * pusher active at the first close; lift reached while grasped; grasp lost before the lift.
Saves close-up strips (PNG: first near, first close, +0.4 s, +1 s, end) for a few failures and successes.

  uv run python scripts/dev/check_grasp_fail.py --run <run> --checkpoint model_N.pt [--level 4] [--num_envs 256]
         [--seed 1] [--frames output/dev/grasp_fail/<name>] [--n_render 48] [--out result.json]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from g1pp.video import use_cpu_gl

use_cpu_gl()

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse  # noqa: E402

from g1pp.tasks.pick_place.env_cfg import make_env_cfg  # noqa: E402
from g1pp.tasks.pick_place.mdp import quantities  # noqa: E402
from g1pp.tasks.pick_place.mdp.pusher import push_state  # noqa: E402
from g1pp.tasks.pick_place.rl_cfg import runner_cfg_for_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--level", type=int, default=4)
ap.add_argument("--num_envs", type=int, default=256)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--frames", default=None)
ap.add_argument("--n_render", type=int, default=48, help="envs rendered (close-ups saved for failures among them)")
ap.add_argument("--out", default=None)
a = ap.parse_args()
torch.manual_seed(a.seed)

cfg = make_env_cfg(num_envs=a.num_envs, push_level=a.level, p_static=0.0)
cfg.seed = a.seed
cfg.events.pop("push")
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)
runner = MjlabOnPolicyRunner(venv, asdict(runner_cfg_for_checkpoint(str(Path(a.run) / a.checkpoint))), device="cuda:0")
runner.load(str(Path(a.run) / a.checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
om = env.observation_manager
perc = dict(zip(om._group_obs_term_names["actor"], om._group_obs_term_cfgs["actor"]))["objects"].func
grasp_term = env.action_manager.get_term("grasp")
W = push_state(env)["world"]
robot, cube = env.scene["robot"], env.scene["cube"]
rb = robot.data
sid = robot.find_sites(("right_grasp",))[0][0]
st = env._g1pp_state

N, T, dev = env.num_envs, int(env.max_episode_length), env.device
B = lambda: torch.zeros(N, dtype=torch.bool, device=dev)  # noqa: E731
F = lambda v=0.0: torch.full((N,), v, device=dev)  # noqa: E731
alive = torch.ones(N, dtype=torch.bool, device=dev)
succ, fell, dropped, carried_ever, grasped_ever = B(), B(), B(), B(), B()
min_dg = F(9.0)
near_t = F(-1.0)  # first step with the grasp site within 4 cm
close_t = F(-1.0)  # first step with closure > 0.5 while within 6 cm
n_close = torch.zeros(N, dtype=torch.long, device=dev)
was_closed = B()
closed_near_steps, th_steps, fi_steps, pa_steps, pinch_steps = F(), F(), F(), F(), F()
push_away = F()  # max xy displacement of the object since the hand first came within 4 cm (before any carry)
near_xy = torch.zeros(N, 2, device=dev)
max_tilt = F()
lift_while_grasped = F(-1.0)
lost_grasp_low = B()  # pinch lost again while the object was < 3 cm up (slipped out / pushed out)
prev_grasped = B()
rel_at_close = torch.zeros(N, 3, device=dev)  # object centre in the grasp-site (wrist) frame at the first close
est_err_close = F(-1.0)
est_valid_close = B()
push_at_close = B()
closure_end, dg_end = F(), F()
ez = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(N, 3)

R = min(a.n_render, N) if a.frames else 0
store = {}  # env -> list of (t, img)
if R:
  import mujoco

  m = env.sim.mj_model
  mjd = mujoco.MjData(m)
  ren = mujoco.Renderer(m, 240, 320)
  cam = mujoco.MjvCamera()
  cam.distance, cam.azimuth, cam.elevation = 0.45, 150.0, -30.0
  opt = mujoco.MjvOption()
  opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
  for e in range(R):
    store[e] = []

obs = venv.get_observations()
for t in range(T):
  with torch.no_grad():
    obs, _, dones, _ = venv.step(policy(obs))
  q = quantities(env)
  site_w = rb.site_pos_w[:, sid]
  site_q = rb.site_quat_w[:, sid]
  closure = (grasp_term._g[:, 0] + 1.0) * 0.5
  dg = q.d_grasp_cube
  near4, near6 = dg < 0.04, dg < 0.06
  min_dg = torch.where(alive, torch.minimum(min_dg, dg), min_dg)
  new_near = alive & near4 & (near_t < 0)
  near_t = torch.where(new_near, torch.full_like(near_t, t), near_t)
  near_xy = torch.where(new_near[:, None], q.cube_w[:, :2], near_xy)
  pre = alive & (near_t >= 0) & ~st["carried"]
  push_away = torch.where(pre, torch.maximum(push_away, torch.norm(q.cube_w[:, :2] - near_xy, dim=-1)), push_away)
  closed = closure > 0.5
  n_close += (alive & closed & ~was_closed & near6).long()
  first_close = alive & closed & near6 & (close_t < 0)
  if first_close.any():
    close_t = torch.where(first_close, torch.full_like(close_t, t), close_t)
    rel = quat_apply_inverse(site_q, q.cube_w - site_w)
    rel_at_close = torch.where(first_close[:, None], rel, rel_at_close)
    cube_p = quat_apply_inverse(rb.root_link_quat_w, q.cube_w - rb.root_link_pos_w)
    err = torch.norm(perc.cube_tr.est - cube_p, dim=-1)
    est_err_close = torch.where(first_close, err, est_err_close)
    est_valid_close = torch.where(first_close, perc.cube_tr.valid, est_valid_close)
    push_at_close = torch.where(first_close, W.active, push_at_close)
  was_closed = torch.where(alive, closed, was_closed)
  cn = alive & closed & near6
  closed_near_steps += cn.float()
  th_steps += (cn & q.contact_thumb).float()
  fi_steps += (cn & q.contact_fingers).float()
  pa_steps += (cn & q.contact_palm).float()
  pinch_steps += (cn & q.grasped).float()
  tilt = torch.acos(quat_apply_inverse(cube.data.root_link_quat_w, ez).abs().amax(-1).clamp(max=1.0))
  max_tilt = torch.where(alive & ~st["carried"], torch.maximum(max_tilt, tilt), max_tilt)
  lift_while_grasped = torch.where(alive & q.grasped, torch.maximum(lift_while_grasped, q.lift), lift_while_grasped)
  lost_grasp_low |= alive & prev_grasped & ~q.grasped & (q.lift < 0.03) & ~st["carried"]
  prev_grasped = torch.where(alive, q.grasped, prev_grasped)
  succ |= alive & q.success
  carried_ever |= alive & st["carried"]
  grasped_ever |= alive & q.grasped
  fell |= alive & env.termination_manager.get_term("robot_fell")
  dropped |= alive & env.termination_manager.get_term("cube_dropped")
  closure_end = torch.where(alive, closure, closure_end)
  dg_end = torch.where(alive, dg, dg_end)
  if R and t % 2 == 0:
    sd = env.sim.data
    for e in range(R):
      if not bool(alive[e]):
        continue
      mjd.qpos[:] = sd.qpos[e].cpu().numpy()
      mjd.qvel[:] = sd.qvel[e].cpu().numpy()
      if m.nmocap:
        mjd.mocap_pos[:] = sd.mocap_pos[e].cpu().numpy()
        mjd.mocap_quat[:] = sd.mocap_quat[e].cpu().numpy()
      mujoco.mj_forward(m, mjd)
      cam.lookat[:] = 0.5 * (mjd.site("robot/right_grasp").xpos + mjd.body("cube/cube").xpos)
      ren.update_scene(mjd, cam, opt)
      store[e].append((t, ren.render().copy()))
  alive &= ~dones.bool()

nl = (min_dg < 0.04) & ~carried_ever & ~succ & ~fell & ~dropped  # "not lifted" (as in failure_breakdown)
ok = succ


def stat(x, m):
  return float(x[m].float().mean()) if m.any() else float("nan")


def med(x, m):
  return float(x[m].float().median()) if m.any() else float("nan")


cs = closed_near_steps.clamp(min=1)
rows = {}
for name, m in (("not_lifted", nl), ("success", ok)):
  rows[name] = {
    "n": int(m.sum()),
    "closed_ever_near": stat(close_t >= 0, m),
    "close_attempts_mean": stat(n_close.float(), m),
    "closed_near_s_median": med(closed_near_steps * env.step_dt, m),
    "frac_closed_with_thumb": stat(th_steps / cs, m & (closed_near_steps > 0)),
    "frac_closed_with_fingers": stat(fi_steps / cs, m & (closed_near_steps > 0)),
    "frac_closed_with_palm": stat(pa_steps / cs, m & (closed_near_steps > 0)),
    "frac_closed_with_pinch": stat(pinch_steps / cs, m & (closed_near_steps > 0)),
    "pinch_ever": stat(grasped_ever, m),
    "lift_while_grasped_max_median_cm": med(lift_while_grasped * 100, m & grasped_ever),
    "grasp_lost_below_3cm": stat(lost_grasp_low, m),
    "pushed_away_cm_median": med(push_away * 100, m),
    "pushed_away_gt3cm": stat(push_away > 0.03, m),
    "tilted_gt20deg": stat(max_tilt > 0.35, m),
    "min_hand_dist_cm_median": med(min_dg * 100, m),
    "rel_at_close_cm_median_xyz": [med(rel_at_close[:, i] * 100, m & (close_t >= 0)) for i in range(3)],
    "rel_at_close_dist_cm_median": med(torch.norm(rel_at_close, dim=-1) * 100, m & (close_t >= 0)),
    "camera_est_err_at_close_cm_median": med(est_err_close * 100, m & (close_t >= 0)),
    "camera_est_err_at_close_gt3cm": stat(est_err_close > 0.03, m & (close_t >= 0)),
    "camera_valid_at_close": stat(est_valid_close, m & (close_t >= 0)),
    "pusher_active_at_close": stat(push_at_close, m & (close_t >= 0)),
    "near_time_s_median": med(near_t * env.step_dt, m),
    "first_close_time_s_median": med(close_t * env.step_dt, m & (close_t >= 0)),
    "closure_at_end_median": med(closure_end, m),
    "hand_dist_at_end_cm_median": med(dg_end * 100, m),
  }
res = {"run": a.run, "checkpoint": a.checkpoint, "level": a.level, "seed": a.seed, "num_envs": N,
       "success": float(succ.float().mean()), "not_lifted": float(nl.float().mean()), "groups": rows}
for name, r in rows.items():
  print(f"== {name} (n={r['n']})")
  for k, v in r.items():
    if k != "n":
      print(f"   {k}: {[round(x, 2) for x in v] if isinstance(v, list) else round(v, 3)}")

if R:
  import imageio

  out = Path(a.frames)
  out.mkdir(parents=True, exist_ok=True)
  picks = [e for e in range(R) if bool(nl[e])][:8] + [e for e in range(R) if bool(ok[e])][:2]
  for e in picks:
    fr = store[e]
    if not fr:
      continue
    ts = [int(near_t[e]), int(close_t[e]) if close_t[e] >= 0 else int(near_t[e]) + 20]
    ts += [ts[1] + 20, ts[1] + 50, fr[-1][0]]
    imgs = []
    for tt in ts:
      j = min(range(len(fr)), key=lambda i: abs(fr[i][0] - tt))
      imgs.append(fr[j][1])
    tag = "notlifted" if bool(nl[e]) else "success"
    imageio.imwrite(out / f"{tag}_e{e}.png", np.concatenate(imgs, 1))
    imageio.mimsave(out / f"{tag}_e{e}.mp4", [f_[1] for f_ in fr], fps=25, macro_block_size=1)
  res["frames"] = str(out)
  res["rendered_not_lifted"] = [e for e in range(R) if bool(nl[e])]
if a.out:
  Path(a.out).parent.mkdir(parents=True, exist_ok=True)
  Path(a.out).write_text(json.dumps(res, indent=1))
print("RESULT " + json.dumps({k: v for k, v in res.items() if k != "groups"}))
