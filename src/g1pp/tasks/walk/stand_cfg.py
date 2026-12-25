"""Standing controller for hand work: hold the spot and the heading while the arm moves.

The walking policy creeps and turns slowly while "standing", which is enough to miss a switch. Real robots change to a
stand mode to use their hands; this is that mode. Same inputs and outputs as the walking task (env_cfg.py: encoders, IMU,
own last action, velocity command), fine-tuned from it: mostly standing, with short stretches of walking so that it can
take over from the walking policy. The position of the pelvis is used in the reward only.
"""

from __future__ import annotations

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from g1pp.tasks.walk.env_cfg import _moving, make_walk_cfg

SETTLE = 1.0  # s after the command stops before the spot to hold is noted


def hold_place(env, dist_std: float, yaw_std: float) -> torch.Tensor:
  """Stay where (and facing as) you were when you came to a stop (simulator pose: reward only)."""
  ent = env.scene["robot"]
  q = ent.data.root_link_quat_w
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  pose = torch.cat((ent.data.root_link_pos_w[:, :2], yaw[:, None]), 1)
  if not hasattr(env, "_g1pp_anchor"):
    env._g1pp_anchor = pose.clone()
    env._g1pp_still = torch.zeros(env.num_envs, device=env.device)
  still = torch.where(_moving(env) | (env.episode_length_buf <= 1), 0.0, env._g1pp_still + env.step_dt)
  env._g1pp_still = still
  env._g1pp_anchor = torch.where((still < SETTLE)[:, None], pose, env._g1pp_anchor)
  gap = (pose[:, :2] - env._g1pp_anchor[:, :2]).norm(dim=1)
  turn = torch.remainder(pose[:, 2] - env._g1pp_anchor[:, 2] + torch.pi, 2 * torch.pi) - torch.pi
  return 0.5 * (torch.exp(-((gap / dist_std) ** 2)) + torch.exp(-((turn / yaw_std) ** 2))) * (still >= SETTLE)


def make_stand_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_walk_cfg(play=play)
  twist = cfg.commands["twist"]
  twist.rel_standing_envs = 0.75
  twist.resampling_time_range = (3.0, 8.0)
  twist.ranges.lin_vel_x = (-0.3, 0.4)
  twist.ranges.lin_vel_y = (-0.2, 0.2)
  twist.ranges.ang_vel_z = (-0.4, 0.4)
  cfg.rewards["hold_place"] = RewardTermCfg(func=hold_place, weight=3.0, params={"dist_std": 0.05, "yaw_std": 0.07})
  cfg.rewards["stand_still"].weight = -8.0
  return cfg


def planted(env, sensor_name: str, dist_std: float, yaw_std: float) -> torch.Tensor:
  """Cost while standing: feet that move, turn or lift from where they were set down (simulator pose and contact: reward
  only). Uses the "still" clock of hold_place, which must be listed before this term."""
  ent = env.scene["robot"]
  if not hasattr(env, "_g1pp_foot_ids"):
    env._g1pp_foot_ids = [ent.body_names.index(f"{s}_ankle_roll_link") for s in ("left", "right")]
  q = ent.data.body_link_quat_w[:, env._g1pp_foot_ids]
  yaw = torch.atan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))
  pose = torch.cat((ent.data.body_link_pos_w[:, env._g1pp_foot_ids, :2], yaw[..., None]), 2)
  if not hasattr(env, "_g1pp_foot_anchor"):
    env._g1pp_foot_anchor = pose.clone()
  still = env._g1pp_still
  env._g1pp_foot_anchor = torch.where((still < SETTLE)[:, None, None], pose, env._g1pp_foot_anchor)
  gap = (pose[..., :2] - env._g1pp_foot_anchor[..., :2]).norm(dim=2)
  turn = torch.remainder(pose[..., 2] - env._g1pp_foot_anchor[..., 2] + torch.pi, 2 * torch.pi) - torch.pi
  moved = (gap / dist_std + turn.abs() / yaw_std).sum(1).clamp(max=4.0)
  lifted = (env.scene[sensor_name].data.found == 0).float().sum(1)
  return (moved + 2.0 * lifted) * (still >= SETTLE)


def make_stand_planted_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The standing controller, fine-tuned once more so that its feet stay where they are (it turned on the spot)."""
  cfg = make_stand_cfg(play=play)
  cfg.rewards["planted"] = RewardTermCfg(func=planted, weight=-1.0, params={
    "sensor_name": "feet_ground_contact", "dist_std": 0.03, "yaw_std": 0.07})
  return cfg
