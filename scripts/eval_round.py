"""One joined round with learned parts: walk to the switch, then turn it. Test and video, successes and failures.

  uv run python scripts/eval_round.py --steer logs/rsl_rl/g1_approach/<run>/model_X.pt \
      --switch logs/rsl_rl/g1_switch_legs/<run>/model_Y.pt

Learned: walking, standing, steering to the panel, turning the switch. Hand-written: the change from walking to
working, from robot-side information only (own speed command small and the panel seen at working distance for 0.6 s,
or 14 s gone). With a six-output steering policy (step 54) the policy decides that itself (14 s limit kept). The outcome is read from the simulator for scoring.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from g1pp.video import use_cpu_gl

use_cpu_gl()

import mjlab  # noqa: E402,F401
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

from g1pp.tasks.approach.mdp import FrozenActor  # noqa: E402
from g1pp.tasks.approach.round import FrozenGRUActor, make_round_cfg  # noqa: E402
from g1pp.tasks.approach import stop  # noqa: E402
from g1pp.tasks.switch import mdp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--steer", required=True)
ap.add_argument("--switch", required=True)
ap.add_argument("--num_envs", type=int, default=256)
ap.add_argument("--seed", type=int, default=321)
ap.add_argument("--video", type=int, default=3)
ap.add_argument("--name", default="round")
ap.add_argument("--stop_at", type=float, default=None, help="six-output steering only: commit line (training used 0.5)")
ap.add_argument("--finder", action="store_true", help="step 57: the learned finder instead of the colour rule")
ap.add_argument("--lever", action="store_true", help="step 63: the learned lever reader instead of the dark-pixel rule")
ap.add_argument("--gauge", action="store_true", help="step 58: a gauge on the panel is read from full-resolution stills")
ap.add_argument("--when", default=None, help="step 60: learned 'start working now' network (g1pp.when_to_work weights)")
ap.add_argument("--chance", type=float, default=0.8, help="--when: start once the predicted chance of success passes this")
ap.add_argument("--hold", type=float, default=0.0, help="--when: seconds the chance has to stay above the line")
ap.add_argument("--device", default="cuda:0")
args = ap.parse_args()

# a steering policy with six outputs also decides when to start working (step 54); otherwise the hand-written rule does
n_out = torch.load(args.steer, map_location="cpu", weights_only=False)["actor_state_dict"]["mlp.4.weight"].shape[0]
LEARNED_STOP = n_out == 6
if args.stop_at is not None:
  stop.READY_AT = args.stop_at
cfg = make_round_cfg(num_envs=args.num_envs, learned_stop=LEARNED_STOP)
if args.finder:
  cfg.observations["actor"].terms["switch"].params["finder"] = True
  cfg.observations["steer"].terms["switch"].params["finder"] = True
if args.lever:
  cfg.observations["actor"].terms["switch"].params["lever_net"] = True
  cfg.observations["steer"].terms["switch"].params["lever_net"] = True
cfg.seed = args.seed
if args.gauge:
  from gauge_round import GaugeRound

  cfg, gauge = GaugeRound.build(cfg, args.num_envs, args.seed)
env = ManagerBasedRlEnv(cfg, device=args.device)
N, dev = env.num_envs, env.device
steer = FrozenGRUActor(Path(args.steer), N, dev)
hand = FrozenActor(Path(args.switch)).to(dev)
obs, _ = env.reset()
legs = env.action_manager.get_term("steer")
om = env.observation_manager
cam_wide = dict(zip(om.active_terms["steer"], om._group_obs_term_cfgs["steer"]))["switch"].func
panel = env.scene["switch"]
goal = mdp.switch_state(env)["goal"].clone()
pid = panel.find_bodies(("panel",))[0][0]
robot = env.scene["robot"]
rel = panel.data.body_link_pos_w[:, pid, :2] - robot.data.root_link_pos_w[:, :2]
start_d = rel.norm(dim=-1).clone()

T, K = int(env.max_episode_length) - 1, min(N, 64)
ready = torch.zeros(N, device=dev)  # seconds the "at the panel" condition has held
t_work = torch.full((N,), float("nan"), device=dev)
stand_err = torch.full((N, 2), float("nan"), device=dev)  # true panel position when work starts (scoring)
fell = torch.zeros(N, dtype=torch.bool, device=dev)
live = torch.ones(N, dtype=torch.bool, device=dev)
log = []
if args.gauge:
  gauge.start(env, cam_wide, legs, args.device)
with torch.inference_mode():
  if args.when:
    from g1pp import when_to_work as WW

    when = WW.WhenToWork(args.when, device=dev)
    history = WW.History(N, obs["steer"].shape[1], env.step_dt, dev)
    held = torch.zeros(N, device=dev)
  for step in range(T):
    t = step * env.step_dt
    seen = obs["steer"]
    v = seen[:, -12:]  # plate centre 3, facing 3, seen, age, lever 2, seen, age (the tracker's output)
    near = ((legs.value[:, :3].norm(dim=-1) < 0.12) & (v[:, 6] > 0.5) & (v[:, 0] > 0.24) & (v[:, 0] < 0.46)
            & (v[:, 1] > -0.25) & (v[:, 1] < 0.08))
    ready = torch.where(near, ready + env.step_dt, torch.zeros_like(ready))
    decided = legs.committed if LEARNED_STOP else ready >= 0.6
    if args.when:  # seen at least once, and the predicted chance of success is high enough
      above = (when.chance(history.push(seen)) > args.chance) & (v[:, 6] > 0.5)
      held = torch.where(above, held + env.step_dt, torch.zeros_like(held))
      decided = above & (held >= args.hold)
    go = (~legs.working) & (decided | (torch.full_like(ready, t) >= 14.0))
    if bool(go.any()):
      ids = go.nonzero().flatten()
      legs.start_work(ids)
      t_work[ids] = torch.where(torch.isnan(t_work[ids]), torch.full_like(t_work[ids], t), t_work[ids])
      pelvis = robot.data.root_link_pose_w[ids]
      d = panel.data.body_link_pos_w[ids, pid] - pelvis[:, :3]
      w, x, y, z = pelvis[:, 3], pelvis[:, 4], pelvis[:, 5], pelvis[:, 6]
      yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
      stand_err[ids] = torch.stack((torch.cos(yaw) * d[:, 0] + torch.sin(yaw) * d[:, 1],
                                    -torch.sin(yaw) * d[:, 0] + torch.cos(yaw) * d[:, 1]), dim=-1)
    steering = steer(obs["steer"])
    working = legs.working[:, None]
    act = torch.where(working, hand(obs["actor"]), torch.zeros(N, 16, device=dev))
    at = mdp.at_goal(env) > 0.5  # state before this action: what an ending episode is judged on
    clear = mdp.tip_lever_distance(env) > 0.06
    sd = env.sim.data
    rec = {"qpos": sd.qpos[:K].cpu().numpy().copy(), "mpos": sd.mocap_pos[:K].cpu().numpy().copy(),
           "mquat": sd.mocap_quat[:K].cpu().numpy().copy(), "lever": np.degrees(panel.data.joint_pos[:K, 0].cpu().numpy()),
           "working": legs.working[:K].cpu().numpy().copy(), "live": live[:K].cpu().numpy().copy()}
    if step % 3 == 0 and "rgb" in cam_wide.debug:
      rec["rgb"] = cam_wide.debug["rgb"][:K].clamp(0, 255).byte().cpu().numpy()
    if args.gauge:
      gauge.step(step, t, go, live)
    log.append(rec)
    obs, _, term, trunc, _ = env.step(torch.cat((act, steering), dim=-1))
    fell |= live & env.termination_manager.get_term("robot_fell")
    live &= ~(term | trunc)
    if step == T - 1:
      break
  turned = at
  clean = at & clear


def share(m):
  return round(float(m.float().mean()), 4)


ok = turned & ~fell
res = {"steer": args.steer, "switch": args.switch, "seeing": "learned finder" if args.finder else "colour rule", "lever": "network" if args.lever else "rule", "stop_rule": f"learned from trial and error (chance {args.chance}, held {args.hold} s)" if args.when else "learned" if LEARNED_STOP else "hand-written",
       "stop_line": stop.READY_AT if LEARNED_STOP else None, "rounds": N, "seed": args.seed,
       "turned_at_end": share(ok), "turned_and_hand_away": share(clean & ~fell), "fell": share(fell),
       "seconds_walking_median": round(float(t_work.nanmedian()), 1),
       "started_by_time_limit": share(t_work >= 13.9),
       "panel_ahead_when_work_starts_m": [round(float(stand_err[:, 0].nanquantile(q)), 3) for q in (0.1, 0.5, 0.9)],
       "panel_left_when_work_starts_m": [round(float(stand_err[:, 1].nanquantile(q)), 3) for q in (0.1, 0.5, 0.9)],
       "work_range_reached": share((stand_err[:, 0] > 0.26) & (stand_err[:, 0] < 0.42) & (stand_err[:, 1] > -0.22)
                                   & (stand_err[:, 1] < 0.07)),
       "turned_by_start_distance": {f"{a}-{b} m": round(float(ok[(start_d >= a) & (start_d < b)].float().mean()), 3)
                                    for a, b in ((0.6, 1.2), (1.2, 1.7), (1.7, 2.3))}}
if args.gauge:
  res.update(gauge.results(ok.cpu().numpy()))
print(json.dumps(res, indent=2))
out = Path("output/inspect/round_learned")
out.mkdir(parents=True, exist_ok=True)
(out / f"{args.name}.json").write_text(json.dumps(res, indent=2))
if args.gauge:
  (out / f"{args.name}_stills.json").write_text(json.dumps({"turned": ok.cpu().tolist(), "stills": gauge.log}))

if args.video:
  import imageio

  good = gauge.full_success(ok.cpu().numpy())[:K] if args.gauge else ok[:K].cpu().numpy()
  pick = [("SUCCESS", i) for i in np.flatnonzero(good)[: args.video]]
  pick += [("FAILURE", i) for i in np.flatnonzero(~good)[: args.video]]
  m = env.sim.mj_model
  d = mujoco.MjData(m)
  ren = mujoco.Renderer(m, 480, 640)
  cam = mujoco.MjvCamera()
  opt = mujoco.MjvOption()
  opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
  font = ImageFont.load_default(size=20)
  frames = []
  for label, i in pick:
    want = "right end UP" if float(goal[i]) > 0 else "right end DOWN"
    rgb, shown, t0 = None, [], time.time()
    for step, rec in enumerate(log):
      if not rec["live"][i]:
        break
      rgb = rec["rgb"][i] if "rgb" in rec else rgb
      if step % 3:
        continue
      d.qpos[:], d.mocap_pos[:], d.mocap_quat[:] = rec["qpos"][i], rec["mpos"][i], rec["mquat"][i]
      if args.gauge:
        gauge.set_scene(m, i)  # before mj_forward, which places the geoms
      mujoco.mj_forward(m, d)
      work = bool(rec["working"][i])
      spot = d.body("switch/panel").xpos
      if work:
        cam.distance, cam.azimuth, cam.elevation = 1.05, 40.0 + np.degrees(np.arctan2(*(spot - d.body("robot/pelvis").xpos)[1::-1])), -18.0
        cam.lookat[:] = spot + np.array([-0.08, 0.0, -0.03])
      else:
        cam.distance, cam.azimuth, cam.elevation = 3.4, 25.0, -35.0
        cam.lookat[:] = 0.5 * (spot + d.body("robot/pelvis").xpos)
      ren.update_scene(d, cam, opt)
      ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
      ren.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
      img = Image.fromarray(ren.render())
      if rgb is not None:
        img.paste(Image.fromarray(rgb).resize((240, 135), Image.NEAREST), (390, 335))
      dr = ImageDraw.Draw(img)
      dr.rectangle((0, 0, 640, 30), fill=(0, 0, 0))
      dr.text((8, 4), f"{'turning the switch' if work else 'walking to it'} | ask: {want} | lever "
              f"{rec['lever'][i]:+.0f} | {step * env.step_dt:4.1f} s", fill=(255, 255, 255), font=font)
      dr.text((390, 312), "robot's camera", fill=(255, 255, 255), font=font)
      if args.gauge:
        gauge.caption(img, i, step, font)
      shown.append(np.asarray(img))
    if shown:
      last = Image.fromarray(shown[-1].copy())
      dr = ImageDraw.Draw(last)
      dr.rectangle((0, 440, 200, 480), fill=(20, 110, 40) if label == "SUCCESS" else (150, 30, 30))
      dr.text((10, 449), label, fill=(255, 255, 255), font=font)
      frames += shown + [np.asarray(last)] * 25
    print(f"clip {label} env {i}: {len(shown)} frames, {time.time() - t0:.0f} s", flush=True)
  if frames:
    vdir = Path("output/video/learned_round")
    vdir.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(vdir / f"{args.name}.mp4"), frames, fps=17, macro_block_size=1)
    print("video", vdir / f"{args.name}.mp4")
