"""Selector switch task: world, events, observations, rewards.

ACTOR inputs come from real-robot sources only (encoders, IMU, own last action, the operator's command, and the head
camera through ``g1pp.switch_perception``). Everything that reads the simulator's switch state is critic, reward or
world construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.sensor import CameraSensor, ContactSensor
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz

from g1pp import finder as FD
from g1pp import lever_net as LN
from g1pp import perception as P
from g1pp import switch_perception as SP

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

THETA = math.radians(45.0)  # the two snap-in positions are +-THETA
AT_GOAL = math.radians(6.0)
LEVER_HALF = (0.015, 0.0325, 0.007)  # out of the panel, along the lever, across it
END_Y = 0.025  # m from the axis: the points at the two lever ends the hand is drawn towards
# finger tips of the right hand: body and point in its frame (from the robot model)
TIPS = (("right_hand_index_1_link", (0.040, -0.002, 0.0)), ("right_hand_middle_1_link", (0.040, -0.002, 0.0)),
        ("right_hand_thumb_2_link", (-0.002, 0.040, 0.0)))
# contact of the switch parts: MuJoCo's default is soft enough for a finger to pass through the light lever
SOLID = {"solref": (0.01, 1.0), "solimp": (0.99, 0.999, 0.001, 0.5, 2.0)}
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")


# ------------------------------------------------------------------------------------------------ world


def switch_spec() -> mujoco.MjSpec:
  """Panel (mocap, posed per episode) with a yellow plate and a two-position lever on a hinge. The entity origin is
  the panel face at the switch axis, +x points into the panel. Collision geoms are group 4 (not rendered)."""
  spec = mujoco.MjSpec()
  spec.compiler.degree = False
  base = spec.worldbody.add_body(name="panel", mocap=True)
  vis = {"contype": 0, "conaffinity": 0, "group": 0, "density": 0.0}
  base.add_geom(name="panel_col", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.01, 0.45, 0.35), pos=(0.01, 0.0, 0.0),
                group=4, priority=2, friction=(0.3, 0.005, 0.0001), **SOLID)
  base.add_geom(name="panel_vis", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.01, 0.45, 0.35), pos=(0.012, 0.0, 0.0),
                rgba=(0.6, 0.6, 0.62, 1.0), **vis)
  base.add_geom(name="plate_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(SP.PLATE_R, 0.003, 0.0),
                quat=(0.7071068, 0.0, 0.7071068, 0.0), rgba=(0.92, 0.72, 0.04, 1.0), **vis)
  lever = base.add_body(name="lever")
  lim = THETA + math.radians(7)
  lever.add_joint(name="turn", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(-1.0, 0.0, 0.0), range=(-lim, lim),
                  limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=0.03, frictionloss=0.08, armature=0.001)
  hx, hy, hz = LEVER_HALF
  lever.add_geom(name="lever_col", type=mujoco.mjtGeom.mjGEOM_BOX, size=(hx - 0.001, hy, hz), pos=(-hx - 0.001, 0, 0),
                 mass=0.08, group=4, priority=2, friction=(1.0, 0.005, 0.0001), **SOLID)
  lever.add_geom(name="lever_vis", type=mujoco.mjtGeom.mjGEOM_BOX, size=LEVER_HALF, pos=(-hx, 0, 0),
                 rgba=(0.04, 0.04, 0.045, 1.0), **vis)
  return spec


def switch_state(env: "ManagerBasedRlEnv") -> dict[str, torch.Tensor]:
  """Per-env buffers of this episode: the commanded position (+-1), the start angle, the detent strength."""
  st = getattr(env, "_g1pp_switch", None)
  if st is None:
    n, dev = env.num_envs, env.device
    st = env._g1pp_switch = {"goal": torch.ones(n, device=dev), "theta0": -torch.full((n,), THETA, device=dev),
                             "detent": torch.full((n,), 0.25, device=dev)}
  return st


def reset_switch(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, x, y, z, yaw, roll, pitch, detent) -> None:
  """World side, every episode: where the switch is, how the panel is turned, which way the lever stands (the command
  is the other position) and how hard it snaps."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.long()
  n, dev = len(env_ids), env.device
  u = lambda r: r[0] + (r[1] - r[0]) * torch.rand(n, device=dev)  # noqa: E731
  sw = env.scene["switch"]
  pos = env.scene.env_origins[env_ids] + torch.stack((u(x), u(y), u(z)), dim=-1)
  quat = quat_from_euler_xyz(u(roll), u(pitch), u(yaw))
  sw.write_mocap_pose_to_sim(torch.cat((pos, quat), dim=-1), env_ids=env_ids)
  side = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
  theta0 = side * THETA + u((-0.035, 0.035))
  sw.write_joint_state_to_sim(theta0[:, None], torch.zeros(n, 1, device=dev), env_ids=env_ids)
  st = switch_state(env)
  st["goal"][env_ids] = -side
  st["theta0"][env_ids] = theta0
  st["detent"][env_ids] = u(detent)


@dataclass(kw_only=True)
class SwitchDetentActionCfg(ActionTermCfg):
  """No action: the lever's snap mechanism (world physics), applied every physics step."""

  def build(self, env: "ManagerBasedRlEnv") -> "SwitchDetentAction":
    return SwitchDetentAction(self, env)


class SwitchDetentAction(ActionTerm):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self._raw = torch.zeros(self.num_envs, 0, device=self.device)

  @property
  def action_dim(self) -> int:
    return 0

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  def process_actions(self, actions: torch.Tensor) -> None:
    pass

  def apply_actions(self) -> None:
    q = self._entity.data.joint_pos[:, 0]
    tau = switch_state(self._env)["detent"] * torch.sin(math.pi * q / THETA)  # away from the middle, holds at +-THETA
    self._entity.set_joint_effort_target(tau[:, None])


# ------------------------------------------------------------------------------------------------ actor observations


class switch_estimate:
  """The switch as the head camera sees it, pelvis frame: plate centre (3), outward normal (3), valid, age_s,
  lever sin 2a, cos 2a, valid, age_s (``switch_perception.OUT_DIM``)."""

  def __init__(self, cfg: ObservationTermCfg, env: "ManagerBasedRlEnv"):
    p = cfg.params
    self.cam: CameraSensor = env.scene[p["sensor_name"]]
    self.robot = env.scene["robot"]
    c = self.cam.cfg
    self.rays = P.pixel_rays(P.Intrinsics.from_fovy(c.width, c.height, p["nominal_fovy"]), env.device)
    ids, _ = self.robot.find_joints(WAIST_JOINTS, preserve_order=True)
    self.waist_ids = torch.tensor(ids, device=env.device)
    self.encoder_noise = p.get("encoder_noise", 0.005)
    self.min_plate = p.get("min_plate", 30)  # pixels; smaller for finding the switch from a distance
    self.max_depth = p.get("max_depth", 1.5)
    self.open_px = p.get("open_px", 1)
    self.finder = FD.Finder(device=env.device) if p.get("finder", False) else None  # step 57: learned seeing
    self.lever_net = LN.LeverNet(device=env.device) if p.get("lever_net", False) else None  # step 63: learned lever
    self.noise = P.SimPerceptionNoise(P.SimPerceptionNoiseCfg(**p.get("camera_extra", {})), env.num_envs, env.device)
    tracker = SP.SwitchTracker(env.num_envs, env.device, env.step_dt)
    self.stream = SP.SimSwitchStream(tracker, p.get("frame_period", 2), p.get("latency_steps", (1, 4)))
    if p.get("render_on_capture", False):
      SP.render_only_when_due(env, self.stream)
    self.debug: dict[str, torch.Tensor] = {}
    self.reset(None)

  def reset(self, env_ids=None):
    if env_ids is None or isinstance(env_ids, slice):
      env_ids = torch.arange(self.cam.data.depth.shape[0], device=self.waist_ids.device)
    self.noise.reset(env_ids)
    self.stream.reset(env_ids)

  def __call__(self, env: "ManagerBasedRlEnv", **kwargs) -> torch.Tensor:
    if not self.stream.capture_due:
      return self.stream.update()
    data = self.cam.data
    depth = self.noise.corrupt_depth(data.depth[..., 0])
    rgb = self.noise.corrupt_rgb(data.rgb[..., :3])
    frame_ok = self.noise.frame_ok()
    waist_q = self.robot.data.joint_pos_biased[:, self.waist_ids]
    waist_q = waist_q + self.encoder_noise * torch.randn_like(waist_q)
    plate_mask = None
    if self.finder is not None:  # in chunks: thousands of pictures at once would not fit
      plate_mask = torch.cat([FD.pick(self.finder.probabilities(r, d)[:, 0], d, self.rays, max_depth=self.max_depth)
                              for r, d in zip(rgb.split(256), depth.split(256))])
    det = SP.detect_switch(rgb, depth, self.rays, waist_q, env._g1pp_gravity, min_plate=self.min_plate,
                           max_depth=self.max_depth, plate_mask=plate_mask,
                           open_px=self.open_px, lever_net=self.lever_net)  # gravity: the IMU term, same pass
    self.debug = {"rgb": rgb, "depth": depth, "plate": det[0], "plate_ok": det[1], "lever": det[2], "lever_ok": det[3]}
    return self.stream.update(det, frame_ok)


def switch_command(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """What the operator asks for: the position to turn to (+1 = right-hand end up, -1 = right-hand end down)."""
  return switch_state(env)["goal"][:, None]


# ------------------------------------------------------------------------------------------------ privileged


def _lever_q(env):
  d = env.scene["switch"].data
  return d.joint_pos[:, 0], d.joint_vel[:, 0]


def _bodies(env, entity: str, names) -> list:
  cache = getattr(env, "_g1pp_body_cache", None)
  if cache is None:
    cache = env._g1pp_body_cache = {}
  if (entity, names) not in cache:
    cache[(entity, names)] = env.scene[entity].find_bodies(names, preserve_order=True)[0]
  return cache[(entity, names)]


def tips_w(env) -> torch.Tensor:
  """[N, 3, 3] true finger tip positions."""
  d = env.scene["robot"].data
  ids = _bodies(env, "robot", tuple(n for n, _ in TIPS))
  local = torch.tensor([p for _, p in TIPS], device=env.device).expand(env.num_envs, 3, 3)
  return d.body_link_pos_w[:, ids] + quat_apply(d.body_link_quat_w[:, ids], local)


def lever_points_w(env) -> torch.Tensor:
  """[N, 2, 3] true positions of the two lever ends (half way out of the panel)."""
  d = env.scene["switch"].data
  i = _bodies(env, "switch", ("lever",))[0]
  local = torch.tensor([(-0.018, END_Y, 0.0), (-0.018, -END_Y, 0.0)], device=env.device).expand(env.num_envs, 2, 3)
  return d.body_link_pos_w[:, i, None] + quat_apply(d.body_link_quat_w[:, i, None].expand(-1, 2, -1), local)


def tip_lever_distance(env) -> torch.Tensor:
  """[N] distance of the nearest finger tip to the nearest lever end."""
  d = tips_w(env)[:, :, None] - lever_points_w(env)[:, None]
  return d.norm(dim=-1).amin((1, 2))


def priv_switch_state(env: "ManagerBasedRlEnv") -> torch.Tensor:
  robot, sw = env.scene["robot"], env.scene["switch"]
  q, qd = _lever_q(env)
  st = switch_state(env)
  base_p, base_q = robot.data.root_link_pos_w, robot.data.root_link_quat_w
  rel = lambda pts: quat_apply_inverse(base_q[:, None].expand(-1, pts.shape[1], -1), pts - base_p[:, None])  # noqa: E731
  pid = _bodies(env, "switch", ("panel",))[0]
  centre = rel(sw.data.body_link_pos_w[:, pid, None])[:, 0]
  into = quat_apply_inverse(base_q, quat_apply(sw.data.body_link_quat_w[:, pid],
                                               torch.tensor((1.0, 0.0, 0.0), device=env.device).expand(env.num_envs, 3)))
  tips, ends = rel(tips_w(env)), rel(lever_points_w(env))
  force = torch.norm(env.scene["arm_panel"].data.force, dim=-1).sum(-1, keepdim=True)
  scalars = torch.stack((q / THETA, qd, st["goal"], st["theta0"] / THETA, st["detent"] * 4.0,
                         (q - st["goal"] * THETA) / THETA), dim=-1)
  return torch.cat((centre, into, tips.flatten(1), ends.flatten(1),
                    (ends[:, :, None] - tips[:, None]).flatten(1) * 5.0, scalars, force / 10.0), dim=-1)


# ------------------------------------------------------------------------------------------------ rewards / metrics


def at_goal(env: "ManagerBasedRlEnv") -> torch.Tensor:
  q, _ = _lever_q(env)
  return ((q - switch_state(env)["goal"] * THETA).abs() < AT_GOAL).float()


def reach(env: "ManagerBasedRlEnv", std: float) -> torch.Tensor:
  """A finger tip near a lever end; full pay once the lever is where it should be, so leaving costs nothing."""
  return torch.where(at_goal(env) > 0.5, 1.0, 1.0 - torch.tanh(tip_lever_distance(env) / std))


def turn(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Share of the way from the start position to the commanded one."""
  q, _ = _lever_q(env)
  st = switch_state(env)
  return ((q - st["theta0"]) / (st["goal"] * THETA - st["theta0"])).clamp(0.0, 1.0)


def success(env: "ManagerBasedRlEnv", clear: float = 0.06) -> torch.Tensor:
  """Turned, resting, and the hand away from it."""
  _, qd = _lever_q(env)
  return at_goal(env) * (tip_lever_distance(env) > clear).float() * (qd.abs() < 0.5).float()


def panel_force(env: "ManagerBasedRlEnv", threshold: float = 8.0) -> torch.Tensor:
  s: ContactSensor = env.scene["arm_panel"]
  return (torch.norm(s.data.force, dim=-1).sum(-1) - threshold).clamp(min=0.0, max=50.0) / 10.0
