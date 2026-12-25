"""Goal A: walk and stand on flat ground with waist and arms commanded from outside, so the head camera can turn and lean and
an arm can reach.

The policy moves the 12 leg joints only. Its inputs are what the G1 has: leg, waist and arm encoders, the pelvis IMU (raw
gyro + the project's gravity estimate from gyro + accelerometer), its own last action and the velocity command, with
a short history. There is no base velocity input (the robot has no sensor for it); the critic may use it.
Built from mjlab's G1 flat velocity task.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1c
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from g1pp import robot as R
from g1pp.tasks.pick_place.mdp.observations import imu

LEG_JOINTS = (r".*_hip_.*_joint", r".*_knee_joint", r".*_ankle_.*_joint")
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
ARM_JOINTS = tuple(f"{s}_{j}_joint" for s in ("left", "right") for j in
                   ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"))
# arm target range in training (rad, offsets from the rest pose): room for reaching forwards and to the side
ARM_LO_L = (-1.9, -0.4, -1.0, -1.3, -1.0, -1.0, -1.0)
ARM_HI_L = (0.3, 1.0, 1.0, 0.9, 1.0, 1.0, 1.0)
ARM_LO_R = (-1.9, -1.0, -1.0, -1.3, -1.0, -1.0, -1.0)
ARM_HI_R = (0.3, 0.4, 1.0, 0.9, 1.0, 1.0, 1.0)
# waist command range (rad): yaw, roll, pitch (negative pitch = lean back, to look up)
WAIST_LO = (-0.35, -0.30, -0.52)
WAIST_HI = (0.35, 0.30, 0.15)


def walk_robot_cfg() -> EntityCfg:
  """G1 + Dex3: mjlab's leg gains (low level, for walking), arm_sdk-style gains for waist and arms."""
  legs = []
  for a in g1c.G1_ARTICULATION.actuators:
    names = tuple(n for n in a.target_names_expr if "hip" in n or "knee" in n or "ankle" in n)
    if names:
      legs.append(BuiltinPositionActuatorCfg(target_names_expr=names, stiffness=a.stiffness, damping=a.damping,
                                             effort_limit=a.effort_limit, armature=a.armature, delay_min_lag=0,
                                             delay_max_lag=4))
  upper = list(R._UPPER)
  roll = [R._pd(("waist_roll_joint",), 200.0, 5.0, 50.0, 2 * g1c.ACTUATOR_5020.reflected_inertia)]
  art = EntityArticulationInfoCfg(actuators=tuple(legs) + tuple(upper) + tuple(roll) + R._DEX3,
                                  soft_joint_pos_limit_factor=0.9)
  return EntityCfg(init_state=g1c.KNEES_BENT_KEYFRAME, collisions=(g1c.FULL_COLLISION,), spec_fn=R.get_spec,
                   articulation=art)


@dataclass(kw_only=True)
class UpperBodyActionCfg(ActionTermCfg):
  """Zero-dimensional action: waist and arms follow an outside command (rate limited), the hands hold still.

  In training both commands are redrawn at random every few seconds, so the legs learn to balance while the robot
  turns, leans or reaches. A controller sets ``manual`` and ``command`` (waist) / ``arm_command`` (absolute targets).
  """

  max_vel: float = 0.6  # rad/s, waist
  arm_max_vel: float = 1.0  # rad/s
  resample_s: tuple[float, float] = (2.0, 5.0)
  p_zero: float = 0.3  # waist stays straight
  p_rest: float = 0.5  # arm stays at rest

  def build(self, env):
    return UpperBodyAction(self, env)


class UpperBodyAction(ActionTerm):
  cfg: UpperBodyActionCfg

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    names = list(self._entity.joint_names)
    self._waist = torch.tensor([names.index(n) for n in WAIST_JOINTS], device=self.device)
    self._arm = torch.tensor([names.index(n) for n in ARM_JOINTS], device=self.device)
    self._hand = torch.tensor([i for i, n in enumerate(names) if "hand" in n], device=self.device)
    n = self.num_envs
    self.command = torch.zeros(n, 3, device=self.device)
    self.current = torch.zeros(n, 3, device=self.device)
    self.arm_rest = self._entity.data.default_joint_pos[:, self._arm].clone()
    self.arm_command = self.arm_rest.clone()
    self.arm_current = self.arm_rest.clone()
    self.hand_command = self._entity.data.default_joint_pos[:, self._hand].clone()  # set by a controller to point
    self.manual = False
    self._left = torch.zeros(n, device=self.device)
    self._arm_left = torch.zeros(n, 2, device=self.device)
    self._raw = torch.zeros(n, 0, device=self.device)
    self._lo = torch.tensor(WAIST_LO, device=self.device)
    self._hi = torch.tensor(WAIST_HI, device=self.device)
    self._alo = torch.tensor((ARM_LO_L, ARM_LO_R), device=self.device)
    self._ahi = torch.tensor((ARM_HI_L, ARM_HI_R), device=self.device)
    self._dt = env.cfg.sim.mujoco.timestep

  @property
  def action_dim(self) -> int:
    return 0

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  def process_actions(self, actions: torch.Tensor) -> None:
    pass

  def _resample(self) -> None:
    lo_s, hi_s = self.cfg.resample_s
    self._left -= self._dt
    due = (self._left <= 0).nonzero().flatten()
    if len(due):
      k = len(due)
      cmd = self._lo + (self._hi - self._lo) * torch.rand(k, 3, device=self.device)
      cmd[torch.rand(k, device=self.device) < self.cfg.p_zero] = 0.0
      self.command[due] = cmd
      self._left[due] = lo_s + (hi_s - lo_s) * torch.rand(k, device=self.device)
    self._arm_left -= self._dt
    for side in range(2):
      due = (self._arm_left[:, side] <= 0).nonzero().flatten()
      if len(due):
        k = len(due)
        off = self._alo[side] + (self._ahi[side] - self._alo[side]) * torch.rand(k, 7, device=self.device)
        off[torch.rand(k, device=self.device) < self.cfg.p_rest] = 0.0
        sl = slice(7 * side, 7 * side + 7)
        self.arm_command[due, sl] = self.arm_rest[due, sl] + off
        self._arm_left[due, side] = lo_s + (hi_s - lo_s) * torch.rand(k, device=self.device)

  def apply_actions(self) -> None:
    d = self._entity.data
    if not self.manual:
      self._resample()
    step = self.cfg.max_vel * self._dt
    self.current += (self.command - self.current).clamp(-step, step)
    step = self.cfg.arm_max_vel * self._dt
    self.arm_current += (self.arm_command - self.arm_current).clamp(-step, step)
    self._entity.set_joint_position_target(self.current - d.encoder_bias[:, self._waist], joint_ids=self._waist)
    self._entity.set_joint_position_target(self.arm_current - d.encoder_bias[:, self._arm], joint_ids=self._arm)
    self._entity.set_joint_position_target(self.hand_command - d.encoder_bias[:, self._hand], joint_ids=self._hand)

  def reset(self, env_ids=None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.current[ids] = 0.0
    self.command[ids] = 0.0
    self.arm_current[ids] = self.arm_rest[ids]
    self.arm_command[ids] = self.arm_rest[ids]
    self.hand_command[ids] = self._entity.data.default_joint_pos[ids][:, self._hand]
    self._left[ids] = 1.0
    self._arm_left[ids] = 1.0


def waist_command(env) -> torch.Tensor:
  """The waist target the controller itself is sending (known on the robot)."""
  return env.action_manager.get_term("upper").current


GAIT_PERIOD = 0.72  # s, one stride
GAIT_STANCE = 0.55  # share of the stride a foot is on the ground


def _phase(env) -> torch.Tensor:
  return (env.episode_length_buf * env.step_dt / GAIT_PERIOD) % 1.0


def _moving(env) -> torch.Tensor:
  return env.command_manager.get_command("twist").norm(dim=1) > 0.08


def gait_clock(env) -> torch.Tensor:
  """The controller's own step timer (sin, cos); zero when no motion is commanded."""
  a = 2 * torch.pi * _phase(env)
  return torch.stack((a.sin(), a.cos()), 1) * _moving(env)[:, None]


def gait_reward(env, sensor_name: str) -> torch.Tensor:
  """Feet on the ground exactly when the clock says so (both while standing). Uses contact sensing: reward only."""
  contact = env.scene[sensor_name].data.found > 0
  p = _phase(env)
  want = torch.stack((p < GAIT_STANCE, (p + 0.5) % 1.0 < GAIT_STANCE), 1)
  want = want | ~_moving(env)[:, None]
  return (contact == want).float().mean(1)


def turn_reward(env, std: float) -> torch.Tensor:
  """Follow the commanded turn rate. The stock term also counts the roll / pitch wobble of stepping as error."""
  cmd = env.command_manager.get_command("twist")[:, 2]
  return torch.exp(-((cmd - env.scene["robot"].data.root_link_ang_vel_b[:, 2]) / std) ** 2)


def stand_still(env) -> torch.Tensor:
  """Penalty while no motion is commanded: the pelvis and the feet must not creep (simulator velocities: reward only)."""
  ent = env.scene["robot"]
  if not hasattr(env, "_g1pp_feet"):
    env._g1pp_feet = [ent.body_names.index(f"{s}_ankle_roll_link") for s in ("left", "right")]
  pelvis = ent.data.root_link_lin_vel_b[:, :2].norm(dim=1) + 0.3 * ent.data.root_link_ang_vel_b[:, 2].abs()
  feet = ent.data.body_link_lin_vel_w[:, env._g1pp_feet, :2].norm(dim=2).sum(1)
  return (pelvis + 0.5 * feet) * ~_moving(env)


def make_walk_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_flat_env_cfg(play=play)
  cfg.scene.entities = {"robot": walk_robot_cfg()}
  legs = SceneEntityCfg("robot", joint_names=LEG_JOINTS)
  seen = SceneEntityCfg("robot", joint_names=LEG_JOINTS + WAIST_JOINTS)
  arms = SceneEntityCfg("robot", joint_names=ARM_JOINTS, preserve_order=True)

  scale = {k: v for k, v in g1c.G1_ACTION_SCALE.items() if "hip" in k or "knee" in k or "ankle" in k}
  cfg.actions = {
    "joint_pos": JointPositionActionCfg(entity_name="robot", actuator_names=LEG_JOINTS, scale=scale,
                                        use_default_offset=True),
    "upper": UpperBodyActionCfg(entity_name="robot"),
  }

  actor = cfg.observations["actor"]
  old = actor.terms
  actor.terms = {
    "imu": ObservationTermCfg(func=imu, params={"add_noise": True}),
    "joint_pos": ObservationTermCfg(func=base_mdp.joint_pos_rel, params={"asset_cfg": seen, "biased": True},
                                    noise=Unoise(n_min=-0.01, n_max=0.01)),
    "joint_vel": ObservationTermCfg(func=base_mdp.joint_vel_rel, params={"asset_cfg": seen},
                                    noise=Unoise(n_min=-1.5, n_max=1.5)),
    "arm_pos": ObservationTermCfg(func=base_mdp.joint_pos_rel, params={"asset_cfg": arms, "biased": True},
                                  noise=Unoise(n_min=-0.01, n_max=0.01)),
    "waist_cmd": ObservationTermCfg(func=waist_command),
    "clock": ObservationTermCfg(func=gait_clock),
    "actions": old["actions"],
    "command": old["command"],
  }
  actor.history_length = 5
  critic = cfg.observations["critic"]
  critic.terms["joint_pos"] = ObservationTermCfg(func=base_mdp.joint_pos_rel, params={"asset_cfg": seen})
  critic.terms["joint_vel"] = ObservationTermCfg(func=base_mdp.joint_vel_rel, params={"asset_cfg": seen})
  critic.terms["arm_pos"] = ObservationTermCfg(func=base_mdp.joint_pos_rel, params={"asset_cfg": arms})
  critic.terms["waist_cmd"] = ObservationTermCfg(func=waist_command)
  critic.terms["clock"] = ObservationTermCfg(func=gait_clock)

  twist = cfg.commands["twist"]
  twist.rel_standing_envs = 0.25
  twist.ranges.lin_vel_x = (-0.5, 0.8)
  twist.ranges.lin_vel_y = (-0.4, 0.4)
  twist.ranges.ang_vel_z = (-0.6, 0.6)
  cfg.curriculum = {}

  pose = cfg.rewards["pose"]
  pose.params["asset_cfg"] = legs
  for k in ("std_walking", "std_running"):
    pose.params[k] = {p: v for p, v in pose.params[k].items() if any(s in p for s in ("hip", "knee", "ankle"))}
  # the torso is turned and leaned on purpose: keep the pelvis upright instead
  cfg.rewards["upright"].params["asset_cfg"].body_names = ("pelvis",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("pelvis",)
  # commands here are slow: the stock widths reward standing still almost as much as following
  cfg.rewards["track_linear_velocity"].params["std"] = 0.25
  cfg.rewards["track_angular_velocity"] = RewardTermCfg(func=turn_reward, weight=2.0, params={"std": 0.3})
  pose.params["std_walking"][r".*hip_yaw.*"] = 0.35  # turning needs the hips to rotate
  cfg.rewards["gait"] = RewardTermCfg(func=gait_reward, weight=1.0, params={"sensor_name": "feet_ground_contact"})
  cfg.rewards["dof_pos_limits"].params = {"asset_cfg": legs}  # waist and arms are commanded from outside
  cfg.rewards["stand_still"] = RewardTermCfg(func=stand_still, weight=-5.0)  # without it the robot creeps 4 cm/s
  return cfg
