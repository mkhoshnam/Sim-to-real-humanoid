"""Action terms: hold-at-default for joints the policy does not drive, and a 1-D Dex3 grasp synergy.

Both map 1:1 to the real robot: every joint gets a PD position target (Unitree low-level
``q, kp, kd`` commands / Dex3 SDK), nothing is applied that the real motors could not do.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from g1pp.robot import synergy_targets

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class HoldJointsActionCfg(ActionTermCfg):
  """Zero-dimensional action: keeps the given joints at their default (standing) targets.

  With ``balance=True`` the leg targets also get an emulated balance-controller feedback (training only: on the real
  robot Unitree's own balance controller does this job and the policy never commands the legs). Per episode a random
  controller is drawn: ankle pitch/roll gains on the measured body tilt and tilt rate (0 = the plain stiff stand) and a
  delay. The emulation reads the simulated pelvis gyro + accelerometer through the same gravity filter as the robot
  (no simulator ground truth), so it behaves like an IMU-based controller. Signs: ``scripts/dev/check_balance.py``.
  """

  joint_names: tuple[str, ...]
  balance: bool = False
  ankle_pitch_kp: tuple[float, float] = (0.0, 0.0)  # rad of ankle target per rad of body pitch
  ankle_pitch_kd: tuple[float, float] = (0.0, 0.0)  # per rad/s of pitch rate
  ankle_roll_kp: tuple[float, float] = (0.0, 0.0)
  ankle_roll_kd: tuple[float, float] = (0.0, 0.0)
  hip_pitch_kp: tuple[float, float] = (0.0, 0.0)  # body reaction to lean, either sign (controllers differ)
  pitch_sign: float = 1.0
  roll_sign: float = 1.0
  delay_steps: tuple[int, int] = (0, 5)  # physics steps (2 ms each)
  max_offset: float = 0.15  # rad, clamp of the feedback on each ankle joint

  def build(self, env: ManagerBasedRlEnv) -> "HoldJointsAction":
    return HoldJointsAction(self, env)


class HoldJointsAction(ActionTerm):
  cfg: HoldJointsActionCfg

  def __init__(self, cfg: HoldJointsActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    ids, names = self._entity.find_joints_by_actuator_names(cfg.joint_names)
    self._ids = torch.tensor(ids, device=self.device, dtype=torch.long)
    self._raw = torch.zeros(self.num_envs, 0, device=self.device)
    if cfg.balance:
      from g1pp.imu import GravityEstimator, GravityEstimatorCfg

      self._ap = torch.tensor([i for i, n in enumerate(names) if "ankle_pitch" in n], device=self.device, dtype=torch.long)
      self._ar = torch.tensor([i for i, n in enumerate(names) if "ankle_roll" in n], device=self.device, dtype=torch.long)
      self._hp = torch.tensor([i for i, n in enumerate(names) if "hip_pitch" in n], device=self.device, dtype=torch.long)
      m = env.sim.mj_model
      s_g, s_a = m.sensor("robot/imu_ang_vel"), m.sensor("robot/imu_lin_acc")
      self._g_sl = slice(int(s_g.adr[0]), int(s_g.adr[0]) + 3)
      self._a_sl = slice(int(s_a.adr[0]), int(s_a.adr[0]) + 3)
      pdt = env.physics_dt if hasattr(env, "physics_dt") else env.step_dt / env.cfg.decimation
      self._est = GravityEstimator(self.num_envs, self.device, pdt, GravityEstimatorCfg(k=0.004))
      n = self.num_envs
      self._gains = torch.zeros(n, 5, device=self.device)
      self._buf_len = cfg.delay_steps[1] + 1
      self._buf = torch.zeros(n, self._buf_len, 3, device=self.device)
      self._delay = torch.zeros(n, dtype=torch.long, device=self.device)
      self._t = 0
      self.reset(None)

  @property
  def action_dim(self) -> int:
    return 0

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  def process_actions(self, actions: torch.Tensor) -> None:
    pass

  def apply_actions(self) -> None:
    d = self._entity.data
    target = d.default_joint_pos[:, self._ids] - d.encoder_bias[:, self._ids]
    if self.cfg.balance:
      sd = self._env.sim.data.sensordata
      gyro, acc = sd[:, self._g_sl], sd[:, self._a_sl]
      g = self._est.update(gyro, acc)
      pitch = torch.atan2(g[:, 0], -g[:, 2])  # > 0: leaning forward
      roll = torch.atan2(g[:, 1], -g[:, 2])
      k = self._gains
      u = torch.stack([self.cfg.pitch_sign * (k[:, 0] * pitch + k[:, 1] * gyro[:, 1]),
                       self.cfg.roll_sign * (k[:, 2] * roll + k[:, 3] * gyro[:, 0]),
                       k[:, 4] * pitch], -1)
      u = u.clamp(-self.cfg.max_offset, self.cfg.max_offset)
      self._t += 1
      self._buf[:, self._t % self._buf_len] = u
      ud = self._buf[torch.arange(self.num_envs, device=self.device), (self._t - self._delay) % self._buf_len]
      target = target.clone()
      target[:, self._ap] += ud[:, 0:1]
      target[:, self._ar] += ud[:, 1:2]
      target[:, self._hp] += ud[:, 2:3]
    self._entity.set_joint_position_target(target, joint_ids=self._ids)

  def reset(self, env_ids=None) -> None:
    if not self.cfg.balance:
      return
    if env_ids is None or isinstance(env_ids, slice):
      env_ids = torch.arange(self.num_envs, device=self.device)
    c = self.cfg
    n = len(env_ids)
    u = lambda r: r[0] + (r[1] - r[0]) * torch.rand(n, device=self.device)  # noqa: E731
    self._gains[env_ids] = torch.stack([u(c.ankle_pitch_kp), u(c.ankle_pitch_kd), u(c.ankle_roll_kp), u(c.ankle_roll_kd),
                                       u(c.hip_pitch_kp)], -1)
    self._delay[env_ids] = torch.randint(c.delay_steps[0], c.delay_steps[1] + 1, (n,), device=self.device)
    self._buf[env_ids] = 0.0
    self._est.reset(env_ids)


@dataclass(kw_only=True)
class RateLimitedJointPositionActionCfg(JointPositionActionCfg):
  """Joint position targets whose change per policy step is limited to max_vel * dt (a target slew-rate limit).

  This is part of the deployed controller: the exact same limiter runs on the robot, so the policy cannot
  ask for faster motion than `max_vel` (rad/s per joint, matched by regex like `scale`).
  """

  max_vel: dict[str, float]
  # v11: per-episode scale on max_vel (training: 0.5-1.0) so the same policy can be run slower on the robot
  speed_scale: tuple[float, float] = (1.0, 1.0)
  # interpolate the target linearly over the control period at the motor-command rate (500 Hz) instead of a 50 Hz
  # staircase; the robot-side controller does the same (arm_sdk takes commands at 500 Hz)
  interpolate: bool = False

  def build(self, env: ManagerBasedRlEnv) -> "RateLimitedJointPositionAction":
    return RateLimitedJointPositionAction(self, env)


class RateLimitedJointPositionAction(JointPositionAction):
  cfg: RateLimitedJointPositionActionCfg

  def __init__(self, cfg: RateLimitedJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    from mjlab.utils.lab_api.string import resolve_matching_names_values

    idx, _, vals = resolve_matching_names_values(cfg.max_vel, self._target_names)
    vmax = torch.full((self.action_dim,), float("inf"), device=self.device)
    vmax[idx] = torch.tensor(vals, device=self.device)
    assert torch.isfinite(vmax).all(), f"max_vel missing for some of {self._target_names}"
    self._max_step0 = vmax * env.step_dt
    self._speed = torch.ones(self.num_envs, 1, device=self.device)
    self._max_step = self._max_step0 * self._speed
    self._cmd = self._offset.clone() if torch.is_tensor(self._offset) else torch.zeros_like(self._raw_actions)
    self._needs_init = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
    self._prev_cmd = self._cmd.clone() if torch.is_tensor(self._cmd) else None
    self._sub = 0
    self._decim = env.cfg.decimation

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)  # desired target (scale/offset/clip)
    if self._needs_init.any():  # first step of an episode: start from the measured (encoder) position
      d = self._entity.data
      meas = d.joint_pos[:, self._target_ids] + d.encoder_bias[:, self._target_ids]
      self._cmd[self._needs_init] = meas[self._needs_init]
      self._needs_init[:] = False
    self._prev_cmd = self._cmd.clone()
    step = (self._processed_actions - self._cmd).clamp(-self._max_step, self._max_step)
    self._cmd = self._cmd + step
    self._processed_actions = self._cmd.clone()
    self._sub = 0

  def apply_actions(self) -> None:
    if not self.cfg.interpolate:
      return super().apply_actions()
    self._sub = min(self._sub + 1, self._decim)
    w = self._sub / self._decim
    target = self._prev_cmd + w * (self._cmd - self._prev_cmd) - self._entity.data.encoder_bias[:, self._target_ids]
    self._entity.set_joint_position_target(target, joint_ids=self._target_ids)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self._needs_init[env_ids] = True
    lo, hi = self.cfg.speed_scale
    if env_ids is None or isinstance(env_ids, slice):
      env_ids = torch.arange(self.num_envs, device=self.device)
    self._speed[env_ids] = lo + (hi - lo) * torch.rand(len(env_ids), 1, device=self.device)
    self._max_step = self._max_step0 * self._speed


@dataclass(kw_only=True)
class GraspSynergyActionCfg(ActionTermCfg):
  """One scalar per hand: -1 = open, +1 = closed, linear in joint space between two poses."""

  joint_names: tuple[str, ...]
  open_pos: tuple[float, ...]
  closed_pos: tuple[float, ...]
  max_rate: float = 5.0  # synergy units (-1..1) per second: full open->close takes >= 0.4 s
  # v11 (training only): per-episode closing-speed scale and per-finger target offset (backlash, finger calibration)
  rate_scale: tuple[float, float] = (1.0, 1.0)
  finger_offset: float = 0.0  # rad, uniform +- per joint per episode

  def build(self, env: ManagerBasedRlEnv) -> "GraspSynergyAction":
    return GraspSynergyAction(self, env)


class GraspSynergyAction(ActionTerm):
  cfg: GraspSynergyActionCfg

  def __init__(self, cfg: GraspSynergyActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    ids, names = self._entity.find_joints(cfg.joint_names, preserve_order=True)
    assert tuple(names) == tuple(cfg.joint_names), (names, cfg.joint_names)
    self._ids = torch.tensor(ids, device=self.device, dtype=torch.long)
    self._open = torch.tensor(cfg.open_pos, device=self.device)
    self._closed = torch.tensor(cfg.closed_pos, device=self.device)
    self._raw = torch.zeros(self.num_envs, 1, device=self.device)
    self._g = -torch.ones(self.num_envs, 1, device=self.device)  # rate-limited synergy command
    self._max_step0 = cfg.max_rate * env.step_dt
    self._max_step = torch.full((self.num_envs, 1), self._max_step0, device=self.device)
    self._foff = torch.zeros(self.num_envs, len(ids), device=self.device)
    self._target = self._open.expand(self.num_envs, -1).clone()

  @property
  def action_dim(self) -> int:
    return 1

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  @property
  def closure(self) -> torch.Tensor:
    """Commanded closure in [0, 1]."""
    return (self._raw[:, 0].clamp(-1.0, 1.0) + 1.0) * 0.5

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw[:] = actions
    g = self._raw.clamp(-1.0, 1.0)
    self._g = self._g + (g - self._g).clamp(-self._max_step, self._max_step)
    self._target = synergy_targets(self._g, self._open, self._closed)

  def apply_actions(self) -> None:
    bias = self._entity.data.encoder_bias[:, self._ids]
    self._entity.set_joint_position_target(self._target + self._foff - bias, joint_ids=self._ids)

  def reset(self, env_ids=None) -> None:
    # start every episode with the hand open
    self._raw[env_ids] = -1.0
    self._g[env_ids] = -1.0
    self._target[env_ids] = self._open
    if env_ids is None or isinstance(env_ids, slice):
      env_ids = torch.arange(self.num_envs, device=self.device)
    k = len(env_ids)
    lo, hi = self.cfg.rate_scale
    self._max_step[env_ids] = self._max_step0 * (lo + (hi - lo) * torch.rand(k, 1, device=self.device))
    self._foff[env_ids] = (2 * torch.rand(k, self._foff.shape[1], device=self.device) - 1) * self.cfg.finger_offset
