"""Why does the walk to the panel fail? (truth used for scoring only)

  uv run python scripts/dev/walk_lost.py logs/rsl_rl/g1_approach/<run>/model_X.pt [--seed 5]

512 starts, mean action, no pushes. A walk "gets there" if at its end the robot is within 15 cm and 20 deg of the
spot. The others are split into: the camera never saw the panel; it saw it and then lost it for good; it still saw it
in the last 2 seconds (so seeing was not the problem).
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from g1pp.video import use_cpu_gl

use_cpu_gl()

import mjlab  # noqa: E402,F401
import torch  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402

import g1pp.tasks  # noqa: E402,F401
from g1pp.tasks.approach import mdp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint")
ap.add_argument("--task", default="G1-Dex3-WalkToSwitch-Cam")
ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--num_envs", type=int, default=512)
ap.add_argument("--finder", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()

dev = "cuda:0"
cfg = load_env_cfg(args.task)
cfg.scene.num_envs = args.num_envs
cfg.seed = args.seed
cfg.events.pop("push_robot", None)
if args.finder:
  cfg.observations["actor"].terms["switch"].params["finder"] = True
env = ManagerBasedRlEnv(cfg, device=dev)
venv = RslRlVecEnvWrapper(env)
runner = MjlabOnPolicyRunner(venv, asdict(load_rl_cfg(args.task)), device=dev)
runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
policy = runner.get_inference_policy(device=dev)
om = env.observation_manager
camera = dict(zip(om.active_terms["actor"], om._group_obs_term_cfgs["actor"]))["switch"].func

N, T = env.num_envs, int(env.max_episode_length)
obs = venv.get_observations()
live = torch.ones(N, dtype=torch.bool, device=dev)
never = torch.ones(N, dtype=torch.bool, device=dev)
last_seen = torch.full((N,), float("nan"), device=dev)
dist = torch.zeros(N, device=dev)
turn = torch.zeros(N, device=dev)
robot, panel = env.scene["robot"], env.scene["switch"]
rel = panel.data.body_link_pos_w[:, panel.find_bodies(("panel",))[0][0], :2] - robot.data.root_link_pos_w[:, :2]
start_d, start_b = rel.norm(dim=-1).clone(), torch.atan2(rel[:, 1], rel[:, 0]).abs()
length = torch.zeros(N, device=dev)
with torch.inference_mode():
  for step in range(T):
    _, d, tu = mdp.pose_error(env)
    dist = torch.where(live, d, dist)
    turn = torch.where(live, tu.abs(), turn)
    v = camera.stream.tracker.valid[:, 0] & (camera.stream.tracker.age[:, 0] < 0.2)
    seen = live & v
    never &= ~seen
    last_seen = torch.where(seen, torch.full_like(last_seen, step * env.step_dt), last_seen)
    length = torch.where(live, torch.full_like(length, step * env.step_dt), length)
    obs, _, dones, _ = venv.step(policy(obs))
    live &= ~dones.bool()
    if not bool(live.any()):
      break

there = (dist < 0.15) & (turn < 0.35)
fail = ~there
lost = fail & ~never & (length - torch.nan_to_num(last_seen, nan=-99.0) > 2.0)
kept = fail & ~never & ~lost


def share(m, among=None):
  if among is None:
    return round(float(m.float().mean()), 4)
  return round(float(m[among].float().mean()), 4) if bool(among.any()) else None


res = {"checkpoint": args.checkpoint, "task": args.task, "finder": args.finder, "starts": N, "seed": args.seed,
       "gets_there": share(there),
       "fails_never_saw_it": share(fail & never), "fails_saw_then_lost": share(lost), "fails_still_seeing": share(kept),
       "gets_there_by_start_bearing": {f"{a}-{b} rad": share(there, (start_b >= a) & (start_b < b))
                                       for a, b in ((0.0, 0.3), (0.3, 0.6), (0.6, 1.0))},
       "gets_there_by_start_distance": {f"{a}-{b} m": share(there, (start_d >= a) & (start_d < b))
                                        for a, b in ((0.6, 1.2), (1.2, 1.7), (1.7, 2.3))}}
print(json.dumps(res, indent=2))
if args.out:
  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  Path(args.out).write_text(json.dumps(res, indent=2))
