"""Walk to the panel AND decide, by the policy itself, when to stop walking and start working (step 54).

A copy of the walk-to-panel task with a sixth output. It is smoothed, and once it passes a threshold the robot is
committed: the walking speeds are forced to zero for the rest of the episode (in a joined round the standing and switch
policies take over at that moment). This replaces the hand-written "speed small, panel seen in range for 0.6 s" rule.
ACTOR inputs are unchanged (real-robot sources only). The simulator's true panel position is used by the critic and the
rewards to say whether the stop was in the hand's working range.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from g1pp.tasks.approach import mdp
from g1pp.tasks.approach.env_cfg import make_env_cfg

READY_GAIN = 0.2  # smoothing of the sixth output per control step (one noisy sample cannot commit)
READY_AT = 0.5


def smooth_ready(ready: torch.Tensor, committed: torch.Tensor, raw: torch.Tensor):
  """The same rule in training and in the joined round."""
  ready = ready + READY_GAIN * (raw.clamp(-1.0, 1.0) - ready)
  return ready, committed | (ready > READY_AT)


@dataclass(kw_only=True)
class StopSteerActionCfg(mdp.SteerActionCfg):
  def build(self, env):
    return StopSteerAction(self, env)


class StopSteerAction(mdp.SteerAction):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    n = self.num_envs
    self._raw = torch.zeros(n, 6, device=self.device)
    self.ready = torch.zeros(n, device=self.device)
    self.committed = torch.zeros(n, dtype=torch.bool, device=self.device)

  @property
  def action_dim(self) -> int:
    return 6

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw[:] = actions
    self.ready, self.committed = smooth_ready(self.ready, self.committed, actions[:, 5])
    a = actions[:, :5].clamp(-1.0, 1.0)
    want = torch.where(a >= 0, a * self.hi, -a * self.lo)
    step = self.cfg.max_rate * self._env.step_dt * (self.hi - self.lo)
    value = self.value + (want - self.value).clamp(-step, step)
    stopped = torch.cat((torch.zeros_like(value[:, :3]), self.value[:, 3:]), dim=1)  # stop, keep the waist
    self.value = torch.where(self.committed[:, None], stopped, value)
    self.upper.command[:, 0] = self.value[:, 3]
    self.upper.command[:, 2] = self.value[:, 4]
    with torch.no_grad():
      self.leg_action = self.walk(self._env.obs_buf["walk"])
    self.legs.process_actions(self.leg_action)

  def reset(self, env_ids=None) -> None:
    super().reset(env_ids)
    ids = slice(None) if env_ids is None else env_ids
    self.ready[ids] = 0.0
    self.committed[ids] = False


# ------------------------------------------------------------------------------------------------ privileged


def stop_state(env) -> torch.Tensor:
  if not hasattr(env, "action_manager"):
    return torch.zeros(env.num_envs, 2, device=env.device)
  t = env.action_manager.get_term("steer")
  return torch.stack((t.ready, t.committed.float()), dim=1)


def in_work_range(env) -> torch.Tensor:
  """The panel is where the hand can work on it (robot's heading frame), and the robot faces it."""
  st = mdp._state(env)
  robot = env.scene["robot"]
  local = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), st["pos"] - robot.data.root_link_pos_w)
  _, _, turn = mdp.pose_error(env)
  ahead, left = local[:, 0], local[:, 1]
  return (ahead > 0.29) & (ahead < 0.39) & (left > -0.17) & (left < 0.02) & (turn.abs() < 0.35)


def committed(env) -> torch.Tensor:
  return env.action_manager.get_term("steer").committed.float()


def stopped_right(env) -> torch.Tensor:
  return committed(env) * in_work_range(env).float()


def stopped_wrong(env) -> torch.Tensor:
  return committed(env) * (~in_work_range(env)).float()


def ready_shaping(env) -> torch.Tensor:
  """A signal at every step, before anything is committed: the sixth output should be high in the working range and
  low outside it. Without it the policy learned never to stop (a random early stop costs the rest of the walk)."""
  ready = env.action_manager.get_term("steer").ready / 0.6
  return torch.where(in_work_range(env), ready.clamp(-1.0, 1.0), -ready.clamp(0.0, 1.0))


def make_stop_env_cfg(play: bool = False, num_envs: int = 2048) -> ManagerBasedRlEnvCfg:
  cfg = make_env_cfg(play=play, num_envs=num_envs)
  old = cfg.actions["steer"]
  cfg.actions = {"steer": StopSteerActionCfg(entity_name="robot", legs=old.legs, upper=old.upper)}
  cfg.observations["critic"].terms["stop"] = ObservationTermCfg(func=stop_state)
  cfg.rewards["stopped_right"] = RewardTermCfg(func=stopped_right, weight=8.0)
  cfg.rewards["stopped_wrong"] = RewardTermCfg(func=stopped_wrong, weight=-2.0)
  cfg.rewards["ready_shaping"] = RewardTermCfg(func=ready_shaping, weight=3.0)
  cfg.metrics["committed_at_end"] = MetricsTermCfg(func=committed, reduce="last")
  cfg.metrics["stopped_right_at_end"] = MetricsTermCfg(func=stopped_right, reduce="last")
  return cfg
