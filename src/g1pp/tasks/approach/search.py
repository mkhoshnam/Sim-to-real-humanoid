"""Walk to the panel, learning to look for it first (step 56). A copy of the walk task; that one is unchanged.

Measured on the step-52 policy: every failure was "the camera never saw the panel" (it starts to the side, outside the
view). Changes, all training only:
  * the panel starts up to 80 deg to the side (test: 52 deg);
  * reward while the camera has found the panel at least once in this episode (the robot's own detector, so turning to
    look pays);
  * penalty for asking the legs to walk before it was ever seen (turning on the spot stays free);
  * the critic is told whether it was found.
Actor inputs and outputs are exactly those of the walk task, so it can be tested and used in its place.
"""

from __future__ import annotations

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from g1pp.tasks.approach import mdp
from g1pp.tasks.approach.env_cfg import make_env_cfg

TRAIN_BEARING = (-1.4, 1.4)


class found:
  """1 from the first time the head camera's detector sees the panel until the episode ends."""

  def __init__(self, cfg: RewardTermCfg, env):
    self.flag = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env._g1pp_found = self.flag
    self.camera = None

  def reset(self, env_ids=None):
    self.flag[slice(None) if env_ids is None else env_ids] = False

  def __call__(self, env) -> torch.Tensor:
    if self.camera is None:
      om = env.observation_manager
      self.camera = dict(zip(om.active_terms["actor"], om._group_obs_term_cfgs["actor"]))["switch"].func
    t = self.camera.stream.tracker
    self.flag |= t.valid[:, 0] & (t.age[:, 0] < 0.2)
    return self.flag.float()


def blind_walk(env) -> torch.Tensor:
  """Forward / sideways speed asked for while the panel has never been seen."""
  return env.action_manager.get_term("steer").cmd[:, :2].norm(dim=-1) * (~env._g1pp_found).float()


def found_state(env) -> torch.Tensor:
  flag = getattr(env, "_g1pp_found", None)
  return torch.zeros(env.num_envs, 1, device=env.device) if flag is None else flag.float()[:, None]


def make_search_env_cfg(play: bool = False, num_envs: int = 2048) -> ManagerBasedRlEnvCfg:
  cfg = make_env_cfg(play=play, num_envs=num_envs)
  cfg.events["reset_approach"].params["bearing"] = TRAIN_BEARING
  cfg.rewards["found"] = RewardTermCfg(func=found, weight=2.0)  # before "blind_walk": it keeps the flag
  cfg.rewards["blind_walk"] = RewardTermCfg(func=blind_walk, weight=-2.0)
  cfg.observations["critic"].terms["found"] = ObservationTermCfg(func=found_state)
  return cfg
