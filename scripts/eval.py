"""Evaluate a trained pick-and-place policy (same perception noise + domain randomisation as training).

  uv run python scripts/eval.py --run logs/rsl_rl/g1_pick_place/<run> [--checkpoint model_4000.pt]
         [--num_envs 512] [--video 6] [--name v3_first_success]

Reports, over one full episode per env: success (cube released on the plate), grasp / lift rates,
falls, cube drops, time-to-success. Saves videos (third-person + head-camera depth/mask inset) and,
with --export, the actor as ONNX (+ JSON with the exact observation/action layout for deployment).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from g1pp.video import EnvVideo, robot_view_inset, use_cpu_gl

use_cpu_gl()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402

from g1pp.tasks.pick_place.env_cfg import make_env_cfg  # noqa: E402
from g1pp.tasks.pick_place.mdp import quantities  # noqa: E402
from g1pp.tasks.pick_place.rl_cfg import ppo_runner_cfg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--checkpoint", default=None, help="default: latest model_*.pt")
ap.add_argument("--num_envs", type=int, default=512)
ap.add_argument("--seed", type=int, default=None, help="environment seed for repeatable comparisons")
ap.add_argument("--video", type=int, default=6, help="episodes (env 0..n-1) in the video, each a different random layout")
ap.add_argument("--clip_s", type=float, default=10.0, help="max seconds per episode in the video")
ap.add_argument("--after_success_s", type=float, default=1.5, help="stop each clip this long after success")
ap.add_argument("--name", default=None, help="video name, e.g. v3_first_success (default <run>_it<N>)")
ap.add_argument("--no_noise", action="store_true", help="disable perception noise (ablation only)")
ap.add_argument("--start", default="mix", choices=["mix", "ready", "down"],
                help="start pose: training mix, ready pose only, or arm hanging at the side only")
ap.add_argument("--start_noise", type=float, default=None, help="per-joint start offset ±rad (training 0.05)")
ap.add_argument("--push_level", type=int, default=0,
                help="v13 moving cube: 0 = static cube; k = every episode uses push stage k (see mdp/pusher.py)")
ap.add_argument("--p_static", type=float, default=0.0, help="fraction of static episodes with --push_level > 0")
ap.add_argument("--export", action="store_true")
ap.add_argument("--out", default=None)
ap.add_argument("--video_dir", default="output/video", help="all videos go here (one mp4: episodes back to back)")
args = ap.parse_args()

run = Path(args.run)
ckpt = Path(args.checkpoint) if args.checkpoint else max(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
if not ckpt.is_absolute() and not ckpt.exists():
  ckpt = run / ckpt
out = Path(args.out) if args.out else run / "eval" / ckpt.stem
out.mkdir(parents=True, exist_ok=True)

cfg = make_env_cfg(num_envs=args.num_envs, push_level=args.push_level, p_static=args.p_static)
if args.seed is not None:
  cfg.seed = args.seed
cfg.events.pop("push")
if args.no_noise:
  cfg.observations["actor"].terms["objects"].params["add_noise"] = False
cfg.events["reset_arm_start"].params["mode"] = args.start
if args.start_noise is not None:
  cfg.events["reset_arm_start"].params["noise"] = args.start_noise
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)
agent_cfg = ppo_runner_cfg()
runner = MjlabOnPolicyRunner(venv, asdict(agent_cfg), device="cuda:0")
runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

N = env.num_envs
T = int(env.max_episode_length)
obs = venv.get_observations()
done_once = torch.zeros(N, dtype=torch.bool, device=env.device)
ever = {k: torch.zeros(N, dtype=torch.bool, device=env.device) for k in ("grasp", "lift", "success", "fell", "dropped")}
t_success = torch.full((N,), float("nan"), device=env.device)
final_success = torch.zeros(N, dtype=torch.bool, device=env.device)
pushed = torch.zeros_like(final_success)
arm_ids = env.action_manager.get_term("arm")._target_ids
peak_qd = torch.zeros(N, device=env.device)  # peak |joint velocity| of the policy joints, per env
qd_log = []  # per-step |joint velocity| per policy joint (live envs), to tell sustained speed from contact spikes
vids = [EnvVideo(env, i, width=480, height=360) for i in range(min(args.video, N))]
_om = env.observation_manager
perc = dict(zip(_om.active_terms["actor"], _om._group_obs_term_cfgs["actor"]))["objects"].func  # for the video inset
step = 0
with torch.inference_mode():
  while not bool(done_once.all()) and step < T + 5:
    act = policy(obs)
    q_prev = quantities(env)
    succ_prev = q_prev.success.clone()
    if args.push_level > 0:
      pushed |= ~done_once & (env._g1pp_push["world"].n_moves > 0)
    obs, rew, dones, extras = venv.step(act)
    step += 1
    q = quantities(env)
    if step == 1:  # layout of each env's (first) episode, in the robot frame
      rb = env.scene["robot"].data
      from mjlab.utils.lab_api.math import quat_apply_inverse
      cube0 = quat_apply_inverse(rb.root_link_quat_w, q.cube_w - rb.root_link_pos_w)
      plate0 = quat_apply_inverse(rb.root_link_quat_w, q.plate_w - rb.root_link_pos_w)
    live = ~done_once
    qd = env.scene["robot"].data.joint_vel[:, arm_ids].abs().amax(-1)
    if step * env.step_dt > 0.5:  # skip the stance-settling transient right after reset
      peak_qd = torch.where(live, torch.maximum(peak_qd, qd), peak_qd)
      qd_log.append(env.scene["robot"].data.joint_vel[live][:, arm_ids].abs().cpu())
    ever["grasp"] |= live & q.grasped
    ever["lift"] |= live & q.grasped & (q.lift > 0.03)
    newly = live & q.success & torch.isnan(t_success)
    t_success[newly] = step * env.step_dt
    ever["success"] |= live & q.success
    tm = env.termination_manager
    ever["fell"] |= live & tm.get_term("robot_fell")
    ever["dropped"] |= live & tm.get_term("cube_dropped")
    # success state right before the episode ended (time-out)
    final_success |= live & dones.bool() & succ_prev
    done_once |= dones.bool()
    if step % 2 == 0:
      dbg = perc.debug
      for v in vids:
        t = step * env.step_dt
        ts_e = float(t_success[v.e])
        if t <= args.clip_s and not (ts_e == ts_e and t > ts_e + args.after_success_s):  # ts_e==ts_e: not NaN
          v.capture(robot_view_inset(dbg["rgb"][v.e].cpu().numpy(), dbg["depth"][v.e].cpu().numpy(),
                                     dbg["mask_cube"][v.e].cpu().numpy(), dbg["mask_plate"][v.e].cpu().numpy(), scale=1))

res = {k: float(v.float().mean()) for k, v in ever.items()}
res["success_at_end"] = float(final_success.float().mean())
ts = t_success[~torch.isnan(t_success)]
res["time_to_success_s_median"] = float(ts.median()) if len(ts) else None
bins = {}
for name, p0 in (("cube", cube0), ("plate", plate0)):
  for lo, hi in ((-0.5, -0.25), (-0.25, -0.1), (-0.1, 0.2)):
    m = (p0[:, 1] >= lo) & (p0[:, 1] < hi)
    if m.any():
      bins[f"{name}_y[{lo:+.2f},{hi:+.2f})"] = f"{float(ever['success'][m].float().mean()):.2f} (n={int(m.sum())})"
res["success_by_region"] = bins
res["arm_peak_joint_speed_after_0.5s_rad_s_median"] = float(peak_qd.median())
if qd_log:
  _qd = torch.cat(qd_log)
  _jn = [env.scene["robot"].joint_names[i] for i in arm_ids.tolist()]
  res["joint_speed_rad_s_p99_over_time"] = {n: round(float(_qd[:, k].quantile(0.99)), 3) for k, n in enumerate(_jn)}
  res["joint_speed_rad_s_max"] = {n: round(float(_qd[:, k].max()), 3) for k, n in enumerate(_jn)}
if args.push_level > 0:
  res["push_level"] = args.push_level
  res["episodes_with_push_started_frac"] = float(pushed.float().mean())
res["num_envs"] = N
res["seed"] = cfg.seed
res["camera_timing"] = "shared_rgbd"
res["checkpoint"] = str(ckpt)
res["perception_noise"] = not args.no_noise
res["start"] = args.start
res["start_noise"] = args.start_noise
print(json.dumps(res, indent=2))
(out / "metrics.json").write_text(json.dumps(res, indent=2))
vdir = Path(args.video_dir)
if vids:
  import imageio

  vdir.mkdir(parents=True, exist_ok=True)
  tag = args.name or run.name.split("_")[-1] + "_" + ckpt.stem.replace("model_", "it")
  frames = []
  for v in vids:  # episodes back to back, a short black gap between them
    frames += v.frames + [np.zeros_like(v.frames[0])] * 8
  imageio.mimsave(str(vdir / f"{tag}.mp4"), frames, fps=25, macro_block_size=1)
  res["video"] = str(vdir / f"{tag}.mp4")
  (out / "metrics.json").write_text(json.dumps(res, indent=2))
print("metrics in", out, "| videos in", vdir)

if args.export:
  print("--export moved to scripts/export_policy.py (policy.onnx + deploy_spec.json)")
