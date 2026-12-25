"""How still a standing controller keeps the robot while it holds the working posture (waist turned and leaned, right
arm out): heading, pelvis and foot motion over 30 s, many robots at once. Simulator poses: scoring only.

  uv run python scripts/inspect/stand_check.py <run directory of the standing controller>
"""

from __future__ import annotations

import math
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg

import g1pp.tasks.walk  # noqa: F401
from g1pp.tasks.walk.env_cfg import make_walk_cfg

ARM = (-0.95, 0.12, 0.2, 0.63, -0.48, 0.38, -0.46)  # right arm, about where it holds the switch
WAIST = (-0.25, 0.0, -0.4)
N, SECONDS = 64, 30.0


def yaw_of(q):
  return torch.atan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))


def wrap(a):
  return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


run = Path(sys.argv[1])
ckpt = max(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
cfg = make_walk_cfg()
cfg.scene.num_envs = N
for name in ("time_out", "fell_over"):
  cfg.terminations.pop(name)
cfg.events.pop("push_robot")
twist = cfg.commands["twist"]
twist.heading_command, twist.rel_standing_envs, twist.rel_heading_envs, twist.rel_forward_envs = False, 1.0, 0.0, 0.0
twist.ranges.heading = None
twist.debug_vis = False
cfg.seed = 5
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)
runner = MjlabOnPolicyRunner(venv, asdict(load_rl_cfg("G1-Dex3-Stand")), device="cuda:0")
runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
upper = env.action_manager.get_term("upper")
upper.manual = True
ent = env.scene["robot"]
feet = [ent.body_names.index(f"{s}_ankle_roll_link") for s in ("left", "right")]
with torch.inference_mode():
  obs, _ = venv.reset()
  down = torch.zeros(N, dtype=torch.bool, device=env.device)
  for i in range(int(SECONDS / env.step_dt)):
    t = i * env.step_dt
    env.command_manager.get_term("twist").vel_command_b[:] = 0.0
    upper.command[:] = torch.tensor(WAIST if t > 2 else (0.0, 0.0, 0.0), device=env.device)
    upper.arm_command[:, 3] = upper.arm_command[:, 10] = 1.45
    if t > 4:
      upper.arm_command[:, 7:] = torch.tensor(ARM, device=env.device)
    obs, *_ = venv.step(policy(obs))
    down |= ent.data.projected_gravity_b[:, 2] > -0.35
    if i == int(3.0 / env.step_dt):
      yaw0 = yaw_of(ent.data.root_link_quat_w).clone()
      pos0 = ent.data.root_link_pos_w[:, :2].clone()
      foot0 = yaw_of(ent.data.body_link_quat_w[:, feet]).clone()
dyaw = wrap(yaw_of(ent.data.root_link_quat_w) - yaw0).abs() * 180 / math.pi
move = (ent.data.root_link_pos_w[:, :2] - pos0).norm(dim=1) * 100
foot = wrap(yaw_of(ent.data.body_link_quat_w[:, feet]) - foot0).abs().amax(1) * 180 / math.pi
for name, v in (("heading change deg", dyaw), ("pelvis moved cm", move), ("foot turned deg", foot)):
  print(f"{name:20s} median {v.median():5.1f}  90th {v.quantile(0.9):5.1f}  max {v.max():5.1f}")
print(f"fell {int(down.sum())}/{N}   {ckpt}")
