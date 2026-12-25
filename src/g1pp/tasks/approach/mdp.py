"""Walk to the panel: a learned steering policy on top of the frozen learned walking policy (walk_a5).

The steering policy gives walking speeds and a waist pose; the walking policy turns the speeds into leg targets exactly
as on the robot. ACTOR inputs of both come from real-robot sources only (encoders, IMU, own last commands, the head
camera through ``g1pp.switch_perception``). The simulator's poses are used by the critic and the rewards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from rsl_rl.modules import MLP, EmpiricalNormalization

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz, yaw_quat

from g1pp.tasks.walk.env_cfg import GAIT_PERIOD, UpperBodyActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

ROOT = Path(__file__).resolve().parents[4]
WALK_POLICY = ROOT / "logs/rsl_rl/g1_walk/2026-12-24_05-51-22_walk_a5/model_6098.pt"
STAND, LATERAL = 0.34, -0.07  # m: where the switch should end up (ahead, left of the pelvis): the switch task's range
# the steering policy's five outputs (-1..1) -> walking speeds (m/s, m/s, rad/s) and waist yaw / pitch (rad)
CMD_LO = (-0.25, -0.25, -0.5, -0.35, -0.50)
CMD_HI = (0.45, 0.25, 0.5, 0.35, 0.10)


class FrozenActor(torch.nn.Module):
  """The walking policy's network and input scaling, loaded from its checkpoint; never trained further."""

  def __init__(self, path: Path):
    super().__init__()
    sd = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
    n_in, n_out = sd["mlp.0.weight"].shape[1], sd["mlp.6.weight"].shape[0]
    self.norm = EmpiricalNormalization(n_in)
    self.mlp = MLP(n_in, n_out, (512, 256, 128), "elu")
    self.norm.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("obs_normalizer.")})
    self.mlp.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("mlp.")})
    self.eval()
    for p in self.parameters():
      p.requires_grad_(False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.mlp(self.norm(x))


@dataclass(kw_only=True)
class SteerActionCfg(ActionTermCfg):
  """5 values: forward, sideways, turn speed, waist yaw, waist pitch."""

  legs: JointPositionActionCfg
  upper: UpperBodyActionCfg
  max_rate: float = 2.0  # of a command's full range per second (no jumps)

  def build(self, env: "ManagerBasedRlEnv") -> "SteerAction":
    return SteerAction(self, env)


class SteerAction(ActionTerm):
  cfg: SteerActionCfg

  def __init__(self, cfg: SteerActionCfg, env: "ManagerBasedRlEnv"):
    super().__init__(cfg, env)
    self.legs = cfg.legs.build(env)
    self.upper = cfg.upper.build(env)
    self.upper.manual = True
    self.walk = FrozenActor(WALK_POLICY).to(self.device)
    n = self.num_envs
    self._raw = torch.zeros(n, 5, device=self.device)
    self.lo = torch.tensor(CMD_LO, device=self.device)
    self.hi = torch.tensor(CMD_HI, device=self.device)
    self.value = torch.zeros(n, 5, device=self.device)  # commands now in force, physical units
    self.leg_action = torch.zeros(n, self.legs.action_dim, device=self.device)

  @property
  def action_dim(self) -> int:
    return 5

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  @property
  def cmd(self) -> torch.Tensor:
    return self.value[:, :3]

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw[:] = actions
    a = actions.clamp(-1.0, 1.0)
    want = torch.where(a >= 0, a * self.hi, -a * self.lo)  # 0 = stand still, waist straight
    step = self.cfg.max_rate * self._env.step_dt * (self.hi - self.lo)
    self.value = self.value + (want - self.value).clamp(-step, step)
    self.upper.command[:, 0] = self.value[:, 3]
    self.upper.command[:, 2] = self.value[:, 4]
    with torch.no_grad():
      self.leg_action = self.walk(self._env.obs_buf["walk"])
    self.legs.process_actions(self.leg_action)

  def apply_actions(self) -> None:
    self.legs.apply_actions()
    self.upper.apply_actions()

  def reset(self, env_ids=None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.value[ids] = 0.0
    self._raw[ids] = 0.0
    self.leg_action[ids] = 0.0
    self.legs.reset(env_ids)
    self.upper.reset(env_ids)


def _steer(env) -> SteerAction:
  return env.action_manager.get_term("steer")


# ------------------------------------------------------------------------------------------------ walking policy inputs


def walk_waist_cmd(env) -> torch.Tensor:
  if not hasattr(env, "action_manager"):  # the observation manager is probing sizes
    return torch.zeros(env.num_envs, 3, device=env.device)
  return _steer(env).upper.current


def walk_clock(env) -> torch.Tensor:
  a = 2 * torch.pi * ((env.episode_length_buf * env.step_dt / GAIT_PERIOD) % 1.0)
  moving = _steer(env).cmd.norm(dim=1) > 0.08
  return torch.stack((a.sin(), a.cos()), 1) * moving[:, None]


def walk_last_action(env) -> torch.Tensor:
  return _steer(env).leg_action


def walk_command(env) -> torch.Tensor:
  return _steer(env).cmd


# ------------------------------------------------------------------------------------------------ steering inputs


def steer_last(env) -> torch.Tensor:
  """The commands now in force, scaled to about -1..1."""
  s = _steer(env)
  return s.value / torch.maximum(s.hi, -s.lo)


# ------------------------------------------------------------------------------------------------ world


def _state(env) -> dict[str, torch.Tensor]:
  """Where the panel was put this episode (world side; critic and rewards only)."""
  st = getattr(env, "_g1pp_approach", None)
  if st is None:
    st = env._g1pp_approach = {"yaw": torch.zeros(env.num_envs, device=env.device),
                               "pos": torch.zeros(env.num_envs, 3, device=env.device)}
  return st


def reset_approach(env: "ManagerBasedRlEnv", env_ids, distance, bearing, facing, height) -> None:
  """World side: the panel somewhere in front of the robot, roughly turned towards it."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.long()
  n, dev = len(env_ids), env.device
  u = lambda r: r[0] + (r[1] - r[0]) * torch.rand(n, device=dev)  # noqa: E731
  d, b = u(distance), u(bearing)
  pos = env.scene.env_origins[env_ids] + torch.stack((d * torch.cos(b), d * torch.sin(b), u(height)), dim=-1)
  yaw = b + u(facing)
  z = torch.zeros(n, device=dev)
  sw = env.scene["switch"]
  sw.write_mocap_pose_to_sim(torch.cat((pos, quat_from_euler_xyz(z, z, yaw)), dim=-1), env_ids=env_ids)
  side = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
  sw.write_joint_state_to_sim(side[:, None] * math.radians(45.0), torch.zeros(n, 1, device=dev), env_ids=env_ids)
  st = _state(env)
  st["yaw"][env_ids] = yaw
  st["pos"][env_ids] = pos


# ------------------------------------------------------------------------------------------------ privileged


def pose_error(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """(position error to the standing spot in the robot's heading frame [N,2], its length [N], heading error [N])."""
  st = _state(env)
  yaw = st["yaw"]
  c, s = torch.cos(yaw), torch.sin(yaw)
  goal = st["pos"][:, :2] - torch.stack((c * STAND - s * LATERAL, s * STAND + c * LATERAL), dim=-1)
  robot = env.scene["robot"]
  err = goal - robot.data.root_link_pos_w[:, :2]
  d3 = torch.cat((err, torch.zeros_like(err[:, :1])), dim=-1)
  local = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), d3)[:, :2]
  q = robot.data.root_link_quat_w
  heading = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  turn = torch.remainder(yaw - heading + math.pi, 2 * math.pi) - math.pi
  return local, err.norm(dim=-1), turn


def priv_approach_state(env) -> torch.Tensor:
  local, d, turn = pose_error(env)
  robot = env.scene["robot"]
  return torch.cat((local, d[:, None], torch.sin(turn)[:, None], torch.cos(turn)[:, None],
                    (local * 10).clamp(-1, 1), (turn * 5).clamp(-1, 1)[:, None],
                    robot.data.root_link_lin_vel_b, robot.data.root_link_ang_vel_b), dim=-1)


# ------------------------------------------------------------------------------------------------ rewards


def closer(env, std: float) -> torch.Tensor:
  _, d, _ = pose_error(env)
  return 1.0 - torch.tanh(d / std)


def facing(env) -> torch.Tensor:
  _, d, turn = pose_error(env)
  return torch.exp(-(turn / 0.35) ** 2) * torch.exp(-d / 0.5)


def arrived(env, pos_tol: float = 0.06, yaw_tol: float = 0.14) -> torch.Tensor:
  """At the standing spot, facing the panel, and standing still."""
  _, d, turn = pose_error(env)
  v = env.scene["robot"].data.root_link_lin_vel_b[:, :2].norm(dim=-1)
  still = _steer(env).cmd.norm(dim=-1) < 0.08
  return ((d < pos_tol) & (turn.abs() < yaw_tol) & (v < 0.12) & still).float()


def look_at(env) -> torch.Tensor:
  """The camera (pelvis heading plus waist yaw) points towards the panel."""
  st = _state(env)
  robot = env.scene["robot"]
  d = st["pos"] - robot.data.root_link_pos_w
  local = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), d)
  bearing = torch.atan2(local[:, 1], local[:, 0]) - _steer(env).upper.current[:, 0]
  return torch.exp(-(torch.remainder(bearing + math.pi, 2 * math.pi) - math.pi).square() / 0.6**2)


def settle(env) -> torch.Tensor:
  """Near the standing spot: the smaller the speed asked for, the better."""
  _, d, turn = pose_error(env)
  asked = _steer(env).cmd.norm(dim=-1)
  return torch.exp(-d / 0.1) * torch.exp(-turn.abs() / 0.3) * torch.exp(-asked / 0.15)


def panel_touch(env) -> torch.Tensor:
  s: ContactSensor = env.scene["robot_panel"]
  return (torch.norm(s.data.force, dim=-1).sum(-1) > 1.0).float()
