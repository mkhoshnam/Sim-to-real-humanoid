"""Push-button task: world, events, observations, rewards.

ACTOR inputs come from real-robot sources only (encoders, IMU, own last action, the head camera through
``g1pp.button_perception``). The simulator's button state is used by the critic, the rewards, to build the world and
to switch the panel's lamp on (world side, as the real panel's electronics do).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.sensor import CameraSensor, ContactSensor
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz

from g1pp import button_perception as BP
from g1pp import finder as FD
from g1pp import perception as P
from g1pp.switch_perception import render_only_when_due
from g1pp.tasks.switch.mdp import SOLID, WAIST_JOINTS, _bodies, tips_w

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

TRAVEL, PRESSED = 0.012, 0.006  # m: button travel, travel that switches the lamp
CAP_R = 0.025
LAMP_OFF, LAMP_ON = (0.25, 0.27, 0.25), (0.15, 0.95, 0.25)


def button_spec() -> mujoco.MjSpec:
  """Panel (mocap, posed per episode), sprung red button, lamp above it. Entity origin = the button's face, +x into
  the panel. Collision geoms are group 4 (not rendered)."""
  spec = mujoco.MjSpec()
  spec.compiler.degree = False
  base = spec.worldbody.add_body(name="panel", mocap=True)
  vis = {"contype": 0, "conaffinity": 0, "group": 0, "density": 0.0}
  turn = (0.7071068, 0.0, 0.7071068, 0.0)
  base.add_geom(name="panel_col", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.01, 0.45, 0.35), pos=(0.042, 0.0, 0.0),
                group=4, priority=2, friction=(0.3, 0.005, 0.0001), **SOLID)
  base.add_geom(name="panel_vis", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.01, 0.45, 0.35), pos=(0.042, 0.0, 0.0),
                rgba=(0.6, 0.6, 0.62, 1.0), **vis)
  base.add_geom(name="collar_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(CAP_R * 1.4, 0.004, 0.0),
                pos=(0.028, 0.0, 0.0), quat=turn, rgba=(0.55, 0.55, 0.57, 1.0), **vis)
  base.add_geom(name="lamp_vis", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.012, 0.0, 0.0), pos=(0.025, 0.0, 0.055),
                rgba=(*LAMP_OFF, 1.0), **vis)
  cap = base.add_body(name="cap", pos=(0.010, 0.0, 0.0))
  cap.add_joint(name="press", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(1.0, 0.0, 0.0), range=(0.0, TRAVEL),
                limited=mujoco.mjtLimited.mjLIMITED_TRUE, stiffness=350.0, damping=6.0)
  cap.add_geom(name="cap_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(CAP_R, 0.010, 0.0), quat=turn, mass=0.05,
               group=4, priority=2, friction=(0.8, 0.005, 0.0001), **SOLID)
  cap.add_geom(name="cap_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(CAP_R, 0.010, 0.0), quat=turn,
               rgba=(0.80, 0.05, 0.04, 1.0), **vis)
  return spec


def button_state(env: "ManagerBasedRlEnv") -> dict[str, torch.Tensor]:
  st = getattr(env, "_g1pp_button", None)
  if st is None:
    n, dev = env.num_envs, env.device
    st = env._g1pp_button = {"deepest": torch.zeros(n, device=dev), "pressed": torch.zeros(n, dtype=torch.bool, device=dev)}
  return st


def reset_button(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, x, y, z, yaw, roll, pitch) -> None:
  """World side, every episode: where the button is and how the panel is turned; button out, lamp off."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.long()
  n, dev = len(env_ids), env.device
  u = lambda r: r[0] + (r[1] - r[0]) * torch.rand(n, device=dev)  # noqa: E731
  bt = env.scene["button"]
  pos = env.scene.env_origins[env_ids] + torch.stack((u(x), u(y), u(z)), dim=-1)
  bt.write_mocap_pose_to_sim(torch.cat((pos, quat_from_euler_xyz(u(roll), u(pitch), u(yaw))), dim=-1), env_ids=env_ids)
  bt.write_joint_state_to_sim(torch.zeros(n, 1, device=dev), torch.zeros(n, 1, device=dev), env_ids=env_ids)
  st = button_state(env)
  st["deepest"][env_ids] = 0.0
  st["pressed"][env_ids] = False


@dataclass(kw_only=True)
class ButtonLampActionCfg(ActionTermCfg):
  """No action: the panel's electronics. The lamp turns green once the button has been pressed, and stays on."""

  def build(self, env: "ManagerBasedRlEnv") -> "ButtonLampAction":
    return ButtonLampAction(self, env)


class ButtonLampAction(ActionTerm):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self._raw = torch.zeros(self.num_envs, 0, device=self.device)
    self._geom = None

  @property
  def action_dim(self) -> int:
    return 0

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  def process_actions(self, actions: torch.Tensor) -> None:
    pass

  def apply_actions(self) -> None:
    st = button_state(self._env)
    travel = self._entity.data.joint_pos[:, 0]
    st["deepest"] = torch.maximum(st["deepest"], travel)
    st["pressed"] |= travel >= PRESSED
    if self._geom is None:
      self._geom = int(self._env.sim.mj_model.geom("button/lamp_vis").id)
      self._on = torch.tensor(LAMP_ON, device=self.device)
      self._off = torch.tensor(LAMP_OFF, device=self.device)
    rgba = self._env.sim.model.geom_rgba
    rgba[:, self._geom, :3] = torch.where(st["pressed"][:, None], self._on, self._off)


class button_estimate:
  """The button as the head camera sees it, pelvis frame (``button_perception.OUT_DIM``)."""

  def __init__(self, cfg: ObservationTermCfg, env: "ManagerBasedRlEnv"):
    p = cfg.params
    self.cam: CameraSensor = env.scene[p["sensor_name"]]
    self.robot = env.scene["robot"]
    c = self.cam.cfg
    self.rays = P.pixel_rays(P.Intrinsics.from_fovy(c.width, c.height, p["nominal_fovy"]), env.device)
    ids, _ = self.robot.find_joints(WAIST_JOINTS, preserve_order=True)
    self.waist_ids = torch.tensor(ids, device=env.device)
    self.encoder_noise = p.get("encoder_noise", 0.005)
    # step 63: learned seeing (cap and lit lamp) instead of the colour rules
    self.finder = FD.Finder(FD.BUTTON_WEIGHTS, device=env.device) if p.get("finder", False) else None
    self.noise = P.SimPerceptionNoise(P.SimPerceptionNoiseCfg(**p.get("camera_extra", {})), env.num_envs, env.device)
    tracker = BP.ButtonTracker(env.num_envs, env.device, env.step_dt)
    self.stream = BP.SimButtonStream(tracker, p.get("frame_period", 2), p.get("latency_steps", (1, 4)))
    if p.get("render_on_capture", False):
      render_only_when_due(env, self.stream)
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
    cap_mask = lamp_mask = None
    if self.finder is not None:  # in chunks: thousands of pictures at once would not fit
      prob = [self.finder.probabilities(r, d) for r, d in zip(rgb.split(256), depth.split(256))]
      cap_mask = torch.cat([FD.pick(q[:, 0], d, self.rays, radius=0.05, max_depth=1.5)
                            for q, d in zip(prob, depth.split(256))])
      lamp_mask = torch.cat([q[:, 1] > 0.5 for q in prob])  # only pixels at the lamp's place count (below)
    det = BP.detect_button(rgb, depth, self.rays, waist_q, env._g1pp_gravity, cap_mask=cap_mask, lamp_mask=lamp_mask)
    self.debug = {"rgb": rgb, "depth": depth, "button": det[0], "ok": det[1], "lamp": det[2]}
    return self.stream.update(det, frame_ok)


# ------------------------------------------------------------------------------------------------ privileged


def face_w(env) -> torch.Tensor:
  """[N, 3] true position of the button's face."""
  d = env.scene["button"].data
  i = _bodies(env, "button", ("cap",))[0]
  local = torch.tensor((-0.010, 0.0, 0.0), device=env.device).expand(env.num_envs, 3)
  return d.body_link_pos_w[:, i] + quat_apply(d.body_link_quat_w[:, i], local)


def tip_face_distance(env) -> torch.Tensor:
  return (tips_w(env) - face_w(env)[:, None]).norm(dim=-1).amin(-1)


def priv_button_state(env: "ManagerBasedRlEnv") -> torch.Tensor:
  robot, bt = env.scene["robot"], env.scene["button"]
  st = button_state(env)
  base_p, base_q = robot.data.root_link_pos_w, robot.data.root_link_quat_w
  rel = lambda pts: quat_apply_inverse(base_q[:, None].expand(-1, pts.shape[1], -1), pts - base_p[:, None])  # noqa: E731
  pid = _bodies(env, "button", ("panel",))[0]
  into = quat_apply_inverse(base_q, quat_apply(bt.data.body_link_quat_w[:, pid],
                                               torch.tensor((1.0, 0.0, 0.0), device=env.device).expand(env.num_envs, 3)))
  face, tips = rel(face_w(env)[:, None]), rel(tips_w(env))
  force = torch.norm(env.scene["arm_panel"].data.force, dim=-1).sum(-1, keepdim=True)
  scalars = torch.stack((bt.data.joint_pos[:, 0] / TRAVEL, bt.data.joint_vel[:, 0], st["deepest"] / TRAVEL,
                         st["pressed"].float()), dim=-1)
  return torch.cat((face[:, 0], into, tips.flatten(1), (face - tips).flatten(1) * 5.0, scalars, force / 10.0), dim=-1)


# ------------------------------------------------------------------------------------------------ rewards / metrics


def pressed(env: "ManagerBasedRlEnv") -> torch.Tensor:
  return button_state(env)["pressed"].float()


def reach(env: "ManagerBasedRlEnv", std: float) -> torch.Tensor:
  """A finger tip near the button face; full pay once it has been pressed, so leaving costs nothing."""
  return torch.where(pressed(env) > 0.5, 1.0, 1.0 - torch.tanh(tip_face_distance(env) / std))


def push_depth(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """How far in the button has been so far, as a share of the travel that switches the lamp."""
  return (button_state(env)["deepest"] / PRESSED).clamp(0.0, 1.0)


def success(env: "ManagerBasedRlEnv", clear: float = 0.08) -> torch.Tensor:
  """Pressed, and the hand away again."""
  return pressed(env) * (tip_face_distance(env) > clear).float()


def hit_force(env: "ManagerBasedRlEnv", threshold: float = 12.0) -> torch.Tensor:
  """Force of the arm and hand on the panel or button above a firm press."""
  total = 0.0
  for name in ("arm_panel", "arm_cap"):
    s: ContactSensor = env.scene[name]
    total = total + torch.norm(s.data.force, dim=-1).sum(-1)
  return (total - threshold).clamp(min=0.0, max=50.0) / 10.0
