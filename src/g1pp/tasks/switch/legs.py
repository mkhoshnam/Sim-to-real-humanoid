"""The switch and button tasks with the legs under the learned standing controller instead of the emulated one.

The hand-work policy is first learned with an emulated balance controller (fast, forgiving). To use it in a real round
it has to work on top of the legs that are actually there: the frozen learned standing policy (stand_a1). This module
turns a hand-work task into that setup, for fine-tuning and for evaluation. The standing policy gets exactly its own
inputs (encoders, IMU, own last action, the waist target the hand policy is sending, a zero speed command).
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from g1pp import robot as R
from g1pp.tasks.approach.mdp import FrozenActor
from g1pp.tasks.pick_place.env_cfg import HELD_JOINTS
from g1pp.tasks.switch.env_cfg import FINGER_KD, FINGER_KP
from g1pp.tasks.walk.env_cfg import ARM_JOINTS, make_walk_cfg, walk_robot_cfg

ROOT = Path(__file__).resolve().parents[4]
STAND_POLICY = ROOT / "logs/rsl_rl/g1_walk/2026-12-24_13-24-34_stand_a1/model_7597.pt"
LEG_PATTERNS = ("_hip_", "_knee_", "_ankle_")


@dataclass(kw_only=True)
class FrozenLegsActionCfg(ActionTermCfg):
  """Zero-dimensional action: the frozen standing policy moves the 12 leg joints."""

  legs: JointPositionActionCfg

  def build(self, env):
    return FrozenLegsAction(self, env)


class FrozenLegsAction(ActionTerm):
  cfg: FrozenLegsActionCfg

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.legs = cfg.legs.build(env)
    self.policy = FrozenActor(STAND_POLICY).to(self.device)
    self.leg_action = torch.zeros(self.num_envs, self.legs.action_dim, device=self.device)
    self._raw = torch.zeros(self.num_envs, 0, device=self.device)

  @property
  def action_dim(self) -> int:
    return 0

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  def process_actions(self, actions: torch.Tensor) -> None:
    with torch.no_grad():
      self.leg_action = self.policy(self._env.obs_buf["walk"])
    self.legs.process_actions(self.leg_action)

  def apply_actions(self) -> None:
    self.legs.apply_actions()

  def reset(self, env_ids=None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.leg_action[ids] = 0.0
    self.legs.reset(env_ids)


def _arm_pos(env) -> torch.Tensor:
  """Both arms' encoders relative to the walking task's rest pose (what the standing policy was trained with)."""
  rest = getattr(env, "_g1pp_walk_arm_rest", None)
  robot = env.scene["robot"]
  if rest is None:
    names = list(robot.joint_names)
    ids = [names.index(n) for n in ARM_JOINTS]
    pose = walk_robot_cfg().init_state.joint_pos  # patterns; those for the legs match no arm joint
    rest = torch.tensor([next((v for p, v in pose.items() if re.fullmatch(p, n)), 0.0) for n in ARM_JOINTS],
                        device=env.device)
    env._g1pp_walk_arm_ids = torch.tensor(ids, device=env.device)
    env._g1pp_walk_arm_rest = rest
  return robot.data.joint_pos_biased[:, env._g1pp_walk_arm_ids] - rest


def _waist_cmd(env) -> torch.Tensor:
  """Waist targets the hand policy is sending now (yaw, roll, pitch)."""
  out = torch.zeros(env.num_envs, 3, device=env.device)
  if not hasattr(env, "action_manager"):  # the observation manager is probing sizes
    return out
  arm = env.action_manager.get_term("arm")
  names = list(arm.target_names)
  out[:, 0] = arm._cmd[:, names.index("waist_yaw_joint")]
  out[:, 2] = arm._cmd[:, names.index("waist_pitch_joint")]
  return out


def _leg_last(env) -> torch.Tensor:
  if not hasattr(env, "action_manager"):
    return torch.zeros(env.num_envs, 12, device=env.device)
  return env.action_manager.get_term("legs").leg_action


def _zeros(env, n: int) -> torch.Tensor:
  return torch.zeros(env.num_envs, n, device=env.device)


def hard_force(env, sensors: tuple[str, ...], threshold: float) -> torch.Tensor:
  """Force of the arm and hand on the panel above a firm touch, in tens of newtons (contact sensing: reward only)."""
  total = sum(torch.norm(env.scene[n].data.force, dim=-1).sum(-1) for n in sensors)
  return (total - threshold).clamp(min=0.0, max=200.0) / 10.0


def with_learned_legs(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
  """Turn a switch or button env config into one with the standing policy on the legs."""
  walk = make_walk_cfg(play=False)
  old = walk.observations["actor"]
  terms = dict(old.terms)
  terms["arm_pos"] = dataclasses.replace(terms["arm_pos"], func=_arm_pos, params={})
  terms["waist_cmd"] = ObservationTermCfg(func=_waist_cmd)
  terms["clock"] = ObservationTermCfg(func=_zeros, params={"n": 2})  # standing: the step timer is silent
  terms["actions"] = ObservationTermCfg(func=_leg_last)
  terms["command"] = ObservationTermCfg(func=_zeros, params={"n": 3})  # asked to stand
  cfg.observations["walk"] = ObservationGroupCfg(terms, enable_corruption=not play, history_length=old.history_length)

  robot = cfg.scene.entities["robot"]
  acts = tuple(dataclasses.replace(a, stiffness=FINGER_KP, damping=FINGER_KD) if a in R._DEX3 else a
               for a in walk_robot_cfg().articulation.actuators)
  robot.articulation = dataclasses.replace(robot.articulation, actuators=acts)

  held = tuple(p for p in HELD_JOINTS if not any(k in p for k in LEG_PATTERNS))
  hold = dataclasses.replace(cfg.actions["hold"], joint_names=held, balance=False)
  actions = {k: v for k, v in cfg.actions.items() if k != "hold"}
  actions["legs"] = FrozenLegsActionCfg(entity_name="robot", legs=walk.actions["joint_pos"])
  actions["hold"] = hold
  cfg.actions = actions
  cfg.events["leg_gains"].params.update(kp_range=(0.9, 1.1), kd_range=(0.9, 1.1))  # the walking task's own spread
  # The first policy slaps the panel (peaks of tens of newtons): in the fine-tune a hit costs more than it saves.
  old_force = "panel_force" if "panel_force" in cfg.rewards else "hit_force"
  cfg.rewards.pop(old_force)
  sensors = ("arm_panel",) + (("arm_cap",) if old_force == "hit_force" else ())
  cfg.rewards["hard_force"] = RewardTermCfg(func=hard_force, weight=-20.0, params={"sensors": sensors, "threshold": 12.0})
  return cfg
