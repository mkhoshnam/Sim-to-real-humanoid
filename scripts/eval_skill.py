"""Evaluate a learned skill (switch, button, walk to the panel) and record what happens, successes and failures.

  uv run python scripts/eval_skill.py --task switch --run logs/rsl_rl/g1_switch/<run> [--checkpoint model_2000.pt]

One episode per environment, deterministic actions, the same randomisation as training (no pushes unless --push).
The outcome is read from the simulator for scoring; the policy sees only its sensors.
  switch   "done": lever within 6 deg of the commanded position at the end; "clean": also the fingers 6 cm away
  button   "done": pressed far enough to light the lamp; "clean": also the hand 8 cm away at the end
  approach "done": at the standing spot, facing the panel and still at the end; "clean": also never touched the panel
Videos: output/video/<task folder>/learned_<name>.mp4, successes then failures, each labelled, with the robot's own
camera picture in the corner.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

from g1pp.video import use_cpu_gl

use_cpu_gl()

import mjlab  # noqa: E402,F401
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True, choices=("switch", "button", "approach", "approach_stop"))
ap.add_argument("--run", required=True)
ap.add_argument("--checkpoint", default=None)
ap.add_argument("--num_envs", type=int, default=512)
ap.add_argument("--seed", type=int, default=123)
ap.add_argument("--video", type=int, default=4, help="up to this many successes and this many failures in the video")
ap.add_argument("--name", default=None)
ap.add_argument("--push", action="store_true", help="keep the random pushes on the robot")
ap.add_argument("--legs", default="emulated", choices=("emulated", "learned"),
                help="switch / button: legs by the emulated balance controller (as in first training) or by the learned "
                     "standing policy (as in a real round)")
ap.add_argument("--stop_at", type=float, default=None, help="approach_stop: commit line for the smoothed sixth output")
ap.add_argument("--finder", action="store_true", help="step 57: the learned finder instead of the colour rule")
ap.add_argument("--lever", action="store_true", help="step 63: switch: the learned lever reader instead of the dark-pixel rule")
ap.add_argument("--device", default="cuda:0")
args = ap.parse_args()

if args.task == "switch":
  from g1pp.tasks.switch import mdp, switch_runner_cfg as runner_cfg
  from g1pp.tasks.switch.env_cfg import make_env_cfg
  FOLDER, ENTITY, OBS_TERM, PUSH_EVENT = "selector_switch", "switch", "switch", "push"
elif args.task == "button":
  from g1pp.tasks.button import button_runner_cfg as runner_cfg, mdp
  from g1pp.tasks.button.env_cfg import make_env_cfg
  FOLDER, ENTITY, OBS_TERM, PUSH_EVENT = "push_button", "button", "button", "push"
else:
  from g1pp.tasks.approach import approach_runner_cfg, approach_stop_runner_cfg, mdp, stop
  from g1pp.tasks.approach.env_cfg import make_env_cfg as make_walk_to_cfg
  STOP = args.task == "approach_stop"  # step 54: success is the policy's own stop, in the hand's working range
  runner_cfg = approach_stop_runner_cfg if STOP else approach_runner_cfg
  make_env_cfg = stop.make_stop_env_cfg if STOP else make_walk_to_cfg
  FOLDER, ENTITY, OBS_TERM, PUSH_EVENT = "walk_to_panel", "switch", "switch", "push_robot"
APPROACH = args.task in ("approach", "approach_stop")
if args.stop_at is not None:
  stop.READY_AT = args.stop_at

run = Path(args.run)
ckpt = Path(args.checkpoint) if args.checkpoint else max(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
if not ckpt.exists():
  ckpt = run / ckpt
cfg = make_env_cfg(num_envs=args.num_envs)
if args.legs == "learned":
  from g1pp.tasks.switch.legs import with_learned_legs
  cfg = with_learned_legs(cfg)
  if not args.push:
    cfg.observations["walk"].enable_corruption = True
if args.finder:
  cfg.observations["actor"].terms[OBS_TERM].params["finder"] = True
if args.lever:
  assert args.task == "switch"
  cfg.observations["actor"].terms["switch"].params["lever_net"] = True
SEEING = "_".join(["finder"] * args.finder + ["lever"] * args.lever)
cfg.seed = args.seed
if not args.push:
  cfg.events.pop(PUSH_EVENT, None)
env = ManagerBasedRlEnv(cfg, device=args.device)
venv = RslRlVecEnvWrapper(env)
runner = MjlabOnPolicyRunner(venv, asdict(runner_cfg()), device=args.device)
runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=args.device)
policy = runner.get_inference_policy(device=args.device)

om = env.observation_manager
camera = dict(zip(om.active_terms["actor"], om._group_obs_term_cfgs["actor"]))[OBS_TERM].func
thing, robot = env.scene[ENTITY], env.scene["robot"]
N, T = env.num_envs, int(env.max_episode_length)
K = min(N, 96)  # environments whose states are kept for the video
obs = venv.get_observations()
live = torch.ones(N, dtype=torch.bool, device=env.device)
flags = lambda: torch.zeros(N, dtype=torch.bool, device=env.device)  # noqa: E731
done_end, clean_end, fell, ever, touched = flags(), flags(), flags(), flags(), flags()
t_done = torch.full((N,), float("nan"), device=env.device)
t_stop = torch.full((N,), float("nan"), device=env.device)  # approach_stop: when the policy committed
peak_force = torch.zeros(N, device=env.device)
panel = thing.find_bodies(("panel",))[0][0]
place = (thing.data.body_link_pos_w[:, panel] - env.scene.env_origins).clone()
final = {k: torch.zeros(N, device=env.device) for k in ("dist", "turn")}


def state():
  """(success now, clean success now, force on the panel now) from the simulator, for scoring only."""
  if args.task == "switch":
    at = mdp.at_goal(env) > 0.5
    return at, at & (mdp.tip_lever_distance(env) > 0.06), torch.norm(env.scene["arm_panel"].data.force, dim=-1).sum(-1)
  if args.task == "button":
    at = mdp.pressed(env) > 0.5
    force = sum(torch.norm(env.scene[n].data.force, dim=-1).sum(-1) for n in ("arm_panel", "arm_cap"))
    return at, mdp.success(env) > 0.5, force
  at = (stop.stopped_right(env) if args.task == "approach_stop" else mdp.arrived(env)) > 0.5
  return at, at & ~touched, torch.norm(env.scene["robot_panel"].data.force, dim=-1).sum(-1)


goal = mdp.switch_state(env)["goal"].clone() if args.task == "switch" else None
detent = mdp.switch_state(env)["detent"].clone() if args.task == "switch" else None
if APPROACH:
  _, start_d, start_turn = mdp.pose_error(env)
  rel = place[:, :2] - (robot.data.root_link_pos_w - env.scene.env_origins)[:, :2]
  start_d, start_bearing = rel.norm(dim=-1).clone(), torch.atan2(rel[:, 1], rel[:, 0]).clone()

log = []  # per step: qpos, mocap, camera image and a caption value of the first K environments
with torch.inference_mode():
  for step in range(T):
    at, clean, _ = state()  # before this action: what an ending episode is judged on
    if APPROACH:
      _, d_now, turn_now = mdp.pose_error(env)
      final["dist"] = torch.where(live, d_now, final["dist"])
      final["turn"] = torch.where(live, turn_now.abs(), final["turn"])
      note = d_now[:K].cpu().numpy() * 100.0
    elif args.task == "switch":
      note = np.degrees(thing.data.joint_pos[:K, 0].cpu().numpy())
    else:
      note = thing.data.joint_pos[:K, 0].cpu().numpy() * 1000.0
    sd = env.sim.data
    rec = {"qpos": sd.qpos[:K].cpu().numpy().copy(), "mpos": sd.mocap_pos[:K].cpu().numpy().copy(),
           "mquat": sd.mocap_quat[:K].cpu().numpy().copy(), "note": np.array(note),
           "live": live[:K].cpu().numpy().copy()}
    if args.task == "button":
      rec["lamp"] = mdp.pressed(env)[:K].cpu().numpy() > 0.5
    if step % 2 == 0 and "rgb" in camera.debug:
      rec["rgb"] = camera.debug["rgb"][:K].clamp(0, 255).byte().cpu().numpy()
    if args.task == "approach_stop":
      t_stop = torch.where(live & (stop.committed(env) > 0.5) & torch.isnan(t_stop),
                           torch.full_like(t_stop, step * env.step_dt), t_stop)
      rec["stopped"] = stop.committed(env)[:K].cpu().numpy() > 0.5
    log.append(rec)
    obs, _, dones, _ = venv.step(policy(obs))
    done = dones.bool()
    ending = live & done
    done_end |= ending & at
    clean_end |= ending & clean
    fell |= live & env.termination_manager.get_term("robot_fell")
    now = live & ~done
    at_now, _, force = state()
    good_now = now & at_now
    t_done = torch.where(good_now & torch.isnan(t_done), torch.full_like(t_done, (step + 1) * env.step_dt), t_done)
    ever |= good_now
    peak_force = torch.where(now, torch.maximum(peak_force, force), peak_force)
    touched |= now & (force > 1.0)
    live &= ~done
    if not bool(live.any()):
      break


def share(mask, among=None):
  if among is not None:
    return round(float(mask[among].float().mean()), 4) if bool(among.any()) else None
  return round(float(mask.float().mean()), 4)


def bins(values, edges):
  return {f"{a:+.2f}..{b:+.2f}": share(done_end, (values >= a) & (values < b)) for a, b in zip(edges[:-1], edges[1:])}


ts = t_done[~torch.isnan(t_done)]
res = {"task": args.task, "legs": args.legs, "seeing": "learned finder" if args.finder else "colour rule", "lever": "network" if args.lever else "rule", "checkpoint": str(ckpt), "episodes": N, "seed": args.seed, "pushes": args.push,
       "done_at_end": share(done_end), "clean_done_at_end": share(clean_end), "done_at_some_time": share(ever),
       "fell": share(fell), "seconds_to_done_median": round(float(ts.median()), 2) if len(ts) else None,
       "force_on_panel_peak_N_median": round(float(peak_force.median()), 1),
       "force_on_panel_peak_N_90pct": round(float(peak_force.quantile(0.9)), 1)}
if args.task in ("switch", "button"):
  res["done_by_ahead_m"] = bins(place[:, 0], np.linspace(0.28, 0.4001, 4))
  res["done_by_sideways_m"] = bins(place[:, 1], np.linspace(-0.20, 0.0501, 4))
  res["done_by_height_m"] = bins(place[:, 2], np.linspace(0.86, 1.0201, 4))
if args.task == "switch":
  res["done_right_end_up"] = share(done_end, goal > 0)
  res["done_right_end_down"] = share(done_end, goal < 0)
  res["done_by_snap_Nm"] = bins(detent, [0.15, 0.22, 0.29, 0.3601])
if args.task == "approach_stop":
  stopped = ~torch.isnan(t_stop)
  res["stop_line"] = stop.READY_AT
  res["stopped_by_itself"] = share(stopped)
  res["in_range_among_stopped"] = share(done_end, stopped)
  res["seconds_to_stop_median"] = round(float(t_stop.nanmedian()), 2) if bool(stopped.any()) else None
if APPROACH:
  res["touched_panel"] = share(touched)
  res["final_distance_m_median"] = round(float(final["dist"].median()), 3)
  res["final_distance_m_90pct"] = round(float(final["dist"].quantile(0.9)), 3)
  res["final_heading_deg_median"] = round(math.degrees(float(final["turn"].median())), 1)
  res["done_by_start_distance_m"] = bins(start_d, [0.6, 1.2, 1.7, 2.3])
  res["done_by_start_bearing_abs_rad"] = bins(start_bearing.abs(), [0.0, 0.3, 0.6, 1.0])
print(json.dumps(res, indent=2))
out = run / "eval" / ckpt.stem
out.mkdir(parents=True, exist_ok=True)
if N >= 256:  # smaller runs are only for videos
  (out / f"metrics{'_legs' if args.legs == 'learned' else ''}{'_push' if args.push else ''}{'_' + SEEING if SEEING else ''}.json").write_text(json.dumps(res, indent=2))

if args.video:
  import imageio

  LABEL = {"switch": ("TURNED", "NOT TURNED"), "button": ("PRESSED", "NOT PRESSED"),
           "approach": ("ARRIVED", "DID NOT ARRIVE"),
           "approach_stop": ("STOPPED IN RANGE", "WRONG OR NO STOP")}[args.task]
  ok = done_end[:K].cpu().numpy()
  pick = [(LABEL[0], i) for i in np.flatnonzero(ok)[: args.video]]
  pick += [(LABEL[1], i) for i in np.flatnonzero(~ok)[: args.video]]
  m = env.sim.mj_model
  d = mujoco.MjData(m)
  ren = mujoco.Renderer(m, 480, 640)
  cam = mujoco.MjvCamera()
  cam.distance, cam.azimuth, cam.elevation = (3.4, 25.0, -35.0) if APPROACH else (1.05, 40.0, -18.0)
  opt = mujoco.MjvOption()
  opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
  font = ImageFont.load_default(size=20)
  lamp = int(m.geom("button/lamp_vis").id) if args.task == "button" else None
  frames = []
  for label, i in pick:
    if args.task == "switch":
      want = f"ask: right end {'UP' if float(goal[i]) > 0 else 'DOWN'}"
    else:
      want = "ask: press the button" if args.task == "button" else "ask: walk to the switch"
    rgb, shown, t0 = None, [], time.time()
    for step, rec in enumerate(log):
      if not rec["live"][i]:
        break
      rgb = rec["rgb"][i] if "rgb" in rec else rgb
      if step % 2:
        continue
      d.qpos[:], d.mocap_pos[:], d.mocap_quat[:] = rec["qpos"][i], rec["mpos"][i], rec["mquat"][i]
      mujoco.mj_forward(m, d)
      if APPROACH:
        cam.lookat[:] = 0.5 * (d.body(f"{ENTITY}/panel").xpos + d.body("robot/pelvis").xpos)
        value = f"{rec['note'][i]:.0f} cm to the spot"
      else:
        cam.lookat[:] = d.body(f"{ENTITY}/panel").xpos + np.array([-0.08, 0.0, -0.03])
        value = f"lever {rec['note'][i]:+.0f} deg" if args.task == "switch" else f"button in {rec['note'][i]:.0f} mm"
      if args.task == "approach_stop" and rec["stopped"][i]:
        value += " | STOPPED"
      if lamp is not None:
        m.geom_rgba[lamp, :3] = mdp.LAMP_ON if rec["lamp"][i] else mdp.LAMP_OFF
      ren.update_scene(d, cam, opt)
      ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0  # CPU rendering: shadows cost most of the time
      ren.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
      img = Image.fromarray(ren.render())
      if rgb is not None:
        img.paste(Image.fromarray(rgb).resize((240, 135), Image.NEAREST), (390, 335))
      dr = ImageDraw.Draw(img)
      dr.rectangle((0, 0, 640, 30), fill=(0, 0, 0))
      dr.text((8, 4), f"learned policy | {want} | {value} | {step * env.step_dt:4.1f} s", fill=(255, 255, 255),
              font=font)
      dr.text((390, 312), "robot's camera", fill=(255, 255, 255), font=font)
      shown.append(np.asarray(img))
    if shown:
      last = Image.fromarray(shown[-1].copy())
      dr = ImageDraw.Draw(last)
      dr.rectangle((0, 440, 200, 480), fill=(20, 110, 40) if label == LABEL[0] else (150, 30, 30))
      dr.text((10, 449), label, fill=(255, 255, 255), font=font)
      frames += shown + [np.asarray(last)] * 30
    print(f"clip {label} env {i}: {len(shown)} frames, {time.time() - t0:.0f} s", flush=True)
  if frames:
    vdir = Path("output/video") / FOLDER
    vdir.mkdir(parents=True, exist_ok=True)
    path = vdir / f"learned_{args.name or ('stop_' if args.task == 'approach_stop' else '') + (SEEING + '_' if SEEING else '') + ckpt.stem.replace('model_', 'it') + ('_learned_legs' if args.legs == 'learned' else '')}.mp4"
    imageio.mimsave(str(path), frames, fps=25, macro_block_size=1)
    print("video", path, "|", sum(x == LABEL[0] for x, _ in pick), "success,",
          sum(x != LABEL[0] for x, _ in pick), "failure")
