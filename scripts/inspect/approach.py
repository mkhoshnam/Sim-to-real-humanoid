"""Goal A, whole round: find the gauge on a panel, walk up to it, read it (or say "not sure"), in physics.
With --press (goal C, first step) the robot then presses the button next to the gauge.

  uv run python scripts/inspect/approach.py --run logs/rsl_rl/g1_walk/<run> --episodes 20 [--video 3] [--press]

What the controller gets: head-camera colour and depth (rendered at 1280x720, with sensor effects), waist encoders
(bias + noise), leg encoders, pelvis IMU (gyro; gravity from gyro + accelerometer), its own commands, and the operator's
scale of the gauge. Frames take 0.5 s to process (measured reader time), the camera is used about every 0.6 s. No
simulator poses: between frames the target is carried forward with leg odometry (leg encoders + gyro).
The simulator is used only to build the world, run the physics and score.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from g1pp.video import use_cpu_gl  # noqa: E402

use_cpu_gl()

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mjlab.entity import EntityCfg  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_rl_cfg  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from scipy import ndimage  # noqa: E402

import odometry as OD  # noqa: E402
import press as PR  # noqa: E402
import render_mujoco as RM  # noqa: E402
import scene as S  # noqa: E402
import world as W  # noqa: E402
from g1pp import gauge3 as G  # noqa: E402
from g1pp import imu as I  # noqa: E402
from g1pp import perception as P  # noqa: E402
from g1pp import robot as R  # noqa: E402
from g1pp.tasks.walk.env_cfg import WAIST_JOINTS, make_walk_cfg  # noqa: E402

INTR = S.INTR
CAM_DEPRESSION = P.D435_PITCH  # camera points this far below horizontal with a straight waist
STAND_OFF = 0.70  # m, pelvis to gauge (horizontal) for reading
FRAME_PERIOD, LATENCY = 0.6, 0.5  # s
AGREE = 0.015  # two views must give the same value within this share of full scale
PUSH = 0.06  # m, fingertip target behind the button face: the soft arm gives way, so this sets the force


class World:
  """Panel + robot for the cameras (physics runs in the training simulator, which has no panel to touch)."""

  def __init__(self, sc: dict, tmp: Path):
    tmp.mkdir(parents=True, exist_ok=True)
    W.face_png(sc).save(tmp / "face.png")
    self.sc = sc
    self.job = {"scene": sc, "meshes": W.build(sc, "face.png"), "lamp": None}
    xml = RM.model_xml(self.job, S.W, S.H, S.FOVY).replace('<camera name="cam"', '<camera name="unused"')
    spec = mujoco.MjSpec.from_string(xml, assets={"face.png": (tmp / "face.png").read_bytes()})
    self.button = PR.button_layout(sc["seed"])
    PR.add_visuals(spec, sc, self.button)
    frame = spec.worldbody.add_frame()
    spec.attach(R.get_spec(), frame=frame, prefix="robot/")
    spec.visual.global_.offwidth, spec.visual.global_.offheight = S.W, S.H
    self.m = spec.compile()
    self.d = mujoco.MjData(self.m)
    self.cam = self.m.camera("robot/d435").id
    r = np.random.default_rng(sc["seed"] + 41)  # mounting / calibration error the robot does not know about
    self.m.cam_pos[self.cam] += r.uniform(-0.005, 0.005, 3)
    tilt = r.uniform(-0.012, 0.012, 3)  # rad
    dq, q = np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(dq, tilt / np.linalg.norm(tilt), float(np.linalg.norm(tilt)))
    mujoco.mju_mulQuat(q, self.m.cam_quat[self.cam].copy(), dq)
    self.m.cam_quat[self.cam] = q
    self.opt = mujoco.MjvOption()
    self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    self.ren = mujoco.Renderer(self.m, S.H, S.W)
    self.third = mujoco.Renderer(self.m, 480, 640)

  def sync(self, root_pose, joint_pos: dict, travel: float = 0.0):
    p, Rm = PR.button_frame(self.sc, self.button)
    self.d.mocap_pos[0] = p + travel * Rm[:, 0]
    if travel >= PR.PRESSED:  # the panel's lamp switches on and stays on
      lamp = self.m.material("lamp_mat")
      lamp.rgba[:] = (0.15, 0.95, 0.25, 1.0)
      lamp.emission[:] = 1.0
    self.d.qpos[self.m.joint("robot/floating_base_joint").qposadr[0]:][:7] = root_pose
    for name, q in joint_pos.items():
      self.d.qpos[self.m.joint("robot/" + name).qposadr[0]] = q
    mujoco.mj_forward(self.m, self.d)

  def frame(self, rng):
    """Head-camera colour + depth with the reflection and the sensor effects of the scene."""
    sc, ren = self.sc, self.ren
    ren.update_scene(self.d, camera=self.cam, scene_option=self.opt)
    rgb = ren.render().copy()
    ren.enable_depth_rendering()
    ren.update_scene(self.d, camera=self.cam, scene_option=self.opt)
    depth = ren.render().astype(np.float32).copy()
    ren.disable_depth_rendering()
    pos, Rm = self.d.cam_xpos[self.cam].copy(), self.d.cam_xmat[self.cam].reshape(3, 3).copy()
    if sc["glare"] and self.job["lamp"] is not None:
      rgb = RM.glare(rgb, self.job, pos, Rm, S, W)
    rgb = rgb.astype(np.float32)
    rgb = np.where(rgb >= 254, 255.0, rgb * sc["gain"])
    if sc["blur"] > 0.2:
      rgb = ndimage.gaussian_filter(rgb, (sc["blur"], sc["blur"], 0))
    rgb += rng.normal(0, sc["noise"], rgb.shape)
    depth += rng.normal(0, 1, depth.shape).astype(np.float32) * 0.0015 * depth**2
    depth[depth > 8] = 0.0
    return np.clip(rgb, 0, 255).astype(np.uint8), depth

  def lamp_from_here(self):
    """World side: put the lamp so that its reflection falls on the dial as seen from the present viewpoint."""
    sc = self.sc
    c, right, up, n = W.frame_of(sc)
    cam = self.d.cam_xpos[self.cam].copy()
    Pt = c + 0.002 * n + sc["glare_at"][0] * sc["radius"] * right + sc["glare_at"][1] * sc["radius"] * up
    v = Pt - cam
    refl = v - 2 * (v @ n) * n
    self.job["lamp"] = (Pt + 1.5 * refl / np.linalg.norm(refl)).tolist()

  def view(self, inset=None, text=""):
    """Third-person picture for the video."""
    cam = mujoco.MjvCamera()
    pelvis = self.d.body("robot/pelvis").xpos
    c = W.frame_of(self.sc)[0]
    cam.lookat[:] = 0.5 * (pelvis + c)
    cam.distance, cam.azimuth, cam.elevation = 2.6, 55.0, -15.0
    if "press" in text or "lamp" in text:  # close-up from the robot's right side, a little behind it
      cr, right, _, n = W.frame_of(self.sc)
      at = PR.button_frame(self.sc, self.button)[0]
      off = 0.9 * right + 0.55 * n
      cam.lookat[:] = at + 0.12 * n
      cam.distance, cam.azimuth, cam.elevation = 1.25, math.degrees(math.atan2(-off[1], -off[0])), -18.0
    self.third.update_scene(self.d, cam, self.opt)
    img = Image.fromarray(self.third.render().copy())
    if inset is not None:
      img.paste(Image.fromarray(inset).resize((256, 144)), (640 - 260, 4))
    if text:
      d = ImageDraw.Draw(img)
      d.rectangle((0, 462, 640, 480), fill=(0, 0, 0))
      d.text((6, 465), text, fill=(255, 255, 255))
      d.text((590, 465), "2x speed", fill=(180, 180, 180))
    return np.asarray(img)


def wrap(a: float) -> float:
  return (a + math.pi) % (2 * math.pi) - math.pi


class Robot:
  """Everything the controller knows: its sensors and the calibrated camera chain."""

  def __init__(self, env, rng):
    self.env = env
    ent = env.scene["robot"]
    self.ent = ent
    names = list(ent.joint_names)
    self.names = names
    self.waist_ids = [names.index(n) for n in WAIST_JOINTS]
    self.leg_ids = [names.index(n) for n in OD.LEG]
    self.rng = rng
    m = env.sim.mj_model
    s = m.sensor("robot/imu_ang_vel")
    self.g_sl = slice(int(s.adr[0]), int(s.adr[0]) + 3)
    self.gyro_bias = rng.uniform(-0.02, 0.02, 3)

  def waist(self) -> np.ndarray:
    d = self.ent.data
    q = d.joint_pos[0, self.waist_ids] + d.encoder_bias[0, self.waist_ids]
    return q.cpu().numpy() + self.rng.uniform(-0.005, 0.005, 3)

  def legs(self) -> np.ndarray:
    d = self.ent.data
    q = d.joint_pos[0, self.leg_ids] + d.encoder_bias[0, self.leg_ids]
    return q.cpu().numpy() + self.rng.uniform(-0.005, 0.005, len(self.leg_ids))

  def gyro(self) -> np.ndarray:
    return self.env.sim.data.sensordata[0, self.g_sl].cpu().numpy() + self.gyro_bias + self.rng.normal(0, 0.02, 3)

  def gravity(self) -> np.ndarray:
    return self.env._g1pp_gravity[0].cpu().numpy()  # the estimate the policy itself uses (gyro + accelerometer)


def level_from(gravity: np.ndarray) -> np.ndarray:
  """Rotation pelvis -> level frame (z up, pelvis heading kept)."""
  up = -gravity / np.linalg.norm(gravity)
  v = np.cross(up, [0.0, 0.0, 1.0])
  c = up[2]
  K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
  return np.eye(3) + K + K @ K / (1 + c)


def to_level(p_opt: np.ndarray, waist: np.ndarray, gravity: np.ndarray) -> np.ndarray:
  p = P.optical_to_pelvis(torch.as_tensor(p_opt, dtype=torch.float32).reshape(-1, 3),
                          torch.as_tensor(waist, dtype=torch.float32)[None].expand(p_opt.reshape(-1, 3).shape[0], 3))
  return (p.numpy() @ level_from(gravity).T).reshape(p_opt.shape)


def find_dials(rgb, depth, near=(0.04, 0.095)):
  """Far-range candidates: things of gauge size that stand out of the panel. [(score, centre_opt, normal_opt, radius)]."""
  fx, fy, cx, cy = INTR
  lum = rgb.astype(np.float32).mean(axis=2)
  out = []
  for _, mid, _, mask, sl in G._proposals(lum, depth, INTR, min_px=250)[:25]:
    yx = np.argwhere(mask) + [sl[0].start, sl[1].start]
    z = depth[yx[:, 0], yx[:, 1]]
    good = (z > 0.2) & (z < 4.5)
    if good.sum() < 100:
      continue
    zc = float(np.median(z[good]))
    ev = np.linalg.eigvalsh(np.cov(yx.T))
    radius = 2 * math.sqrt(ev[1]) * zc / fx
    if not near[0] < radius < near[1]:
      continue
    centre = np.array([(mid[1] + 0.5 - cx) / fx * zc, (mid[0] + 0.5 - cy) / fy * zc, zc])
    inner = ndimage.binary_erosion(mask, iterations=max(int(0.25 * math.sqrt(mask.sum() / math.pi)), 1))
    vals = lum[sl][inner]
    if len(vals) < 30:
      continue
    detail = float(np.std(vals) / max(np.percentile(vals, 75), 20.0))  # a dial has marks and a needle inside
    # depth around the dial: the panel behind it gives the direction the face points to
    r_px = radius * fx / zc
    yy, xx = np.mgrid[max(int(mid[0] - 2.6 * r_px), 0):min(int(mid[0] + 2.6 * r_px), lum.shape[0]):4,
                      max(int(mid[1] - 2.6 * r_px), 0):min(int(mid[1] + 2.6 * r_px), lum.shape[1]):4]
    zz = depth[yy, xx]
    ok = (zz > 0.2) & (zz < 4.5) & (np.hypot(yy - mid[0], xx - mid[1]) > 1.4 * r_px)
    if ok.sum() < 50:
      continue
    pts = np.stack(((xx[ok] + 0.5 - cx) / fx * zz[ok], (yy[ok] + 0.5 - cy) / fy * zz[ok], zz[ok]), 1)
    n, _ = G._plane(pts, iters=6, floor=0.01)
    out.append((detail, centre, n, radius))
  out.sort(key=lambda o: -o[0])
  return out


def structure(depth, waist, gravity):
  """Something standing in front (not floor): its middle in the level frame, or None."""
  fx, fy, cx, cy = INTR
  yy, xx = np.mgrid[4:depth.shape[0]:8, 4:depth.shape[1]:8]
  z = depth[yy, xx]
  ok = (z > 0.4) & (z < 4.5)
  if ok.sum() < 150:
    return None
  pts = to_level(np.stack(((xx[ok] + 0.5 - cx) / fx * z[ok], (yy[ok] + 0.5 - cy) / fy * z[ok], z[ok]), 1), waist, gravity)
  up = pts[(pts[:, 2] > -0.2) & (pts[:, 2] < 1.0) & (np.hypot(pts[:, 0], pts[:, 1]) > 0.6)]  # pelvis is ~0.75 m up
  return np.median(up, axis=0) if len(up) > 150 else None


class Target:
  """The gauge as the robot remembers it, in the level frame at the pelvis (x forward, y left, z up)."""

  def __init__(self, p, face_dir, weight):
    self.p, self.face, self.w, self.age = p.copy(), face_dir.copy(), weight, 0.0

  def move(self, disp, dyaw, dt):
    """The pelvis moved by ``disp`` and turned by ``dyaw``."""
    Rz = np.array([[math.cos(dyaw), math.sin(dyaw)], [-math.sin(dyaw), math.cos(dyaw)]])
    self.p[:2] = Rz @ (self.p[:2] - disp)
    self.face = Rz @ self.face
    self.w *= math.exp(-dt / 4.0)  # old information counts less
    self.age += dt

  def update(self, p, face_dir, weight):
    # the camera is far better than the prediction from commands (the legs do not follow them exactly)
    k = float(np.clip(weight / (weight + 0.2 * self.w), 0.5, 1.0))
    self.p += k * (p - self.p)
    f = self.face + k * (face_dir - self.face)
    self.face = f / max(np.linalg.norm(f), 1e-6)
    self.w, self.age = min(self.w + weight, 6.0), 0.0


def measure(rgb, depth, waist, gravity, target):
  """Candidate dial matching the remembered one (or the most dial-like), as (position, facing direction, weight)."""
  cands = find_dials(rgb, depth)
  best = None
  for detail, c_opt, n_opt, _ in cands:
    p = to_level(c_opt, waist, gravity)
    face = (level_from(gravity) @ (P.optical_to_pelvis_rotation(torch.as_tensor(waist, dtype=torch.float32)[None])[0]
                                   .numpy() @ n_opt))[:2]
    if np.linalg.norm(face) < 0.3 or detail < 0.06:
      continue
    if target is not None:
      gap = np.linalg.norm(p - target.p)
      if gap > 0.25 + 0.15 * np.linalg.norm(target.p[:2]):
        continue
      score = detail - gap
    else:
      score = detail
    if best is None or score > best[0]:
      best = (score, p, face / np.linalg.norm(face), 1.0 / max(c_opt[2] ** 2, 0.25))
  return None if best is None else best[1:]


class Episode:
  def __init__(self, env, venv, policy, world: World, seed: int, video: bool):
    self.env, self.venv, self.policy, self.world = env, venv, policy, world
    self.rng = np.random.default_rng(seed + 5)
    self.robot = Robot(env, self.rng)
    self.ent = env.scene["robot"]
    self.twist = env.command_manager.get_term("twist")
    self.upper = env.action_manager.get_term("upper")
    self.upper.manual = True
    self.dt = env.step_dt
    self.t = 0.0
    self.frames = [] if video else None
    self.last_rgb, self.note = None, ""
    self.down = False  # the robot's own view (IMU tilt over 60 degrees): the controller stops
    self.fell = False  # simulator truth, for the score only
    self.min_gap = 9.0
    self.panel = env.scene["panel"]
    self.log = None
    self.travel = 0.0
    self.odom = OD.Odometry()
    self.motion = (np.zeros(2), 0.0)  # pelvis displacement and turn in the last control step
    self.marks: list[Target] = []  # remembered things, carried along with the robot
    self.min_gap_t = 0.0

  def truth_xy(self) -> list:
    """Gauge position in the pelvis-heading frame (scoring / diagnosis only)."""
    c = W.frame_of(self.world.sc)[0]
    q = self.ent.data.root_link_quat_w[0].cpu().numpy()
    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    d = c - (self.ent.data.root_link_pos_w[0] - self.env.scene.env_origins[0]).cpu().numpy()
    return np.round([math.cos(yaw) * d[0] + math.sin(yaw) * d[1], -math.sin(yaw) * d[0] + math.cos(yaw) * d[1]], 2).tolist()

  def truth_rel(self, p_world) -> np.ndarray:
    """A world point in the pelvis-heading frame (scoring / diagnosis only)."""
    q = self.ent.data.root_link_quat_w[0].cpu().numpy()
    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    d = p_world - (self.ent.data.root_link_pos_w[0] - self.env.scene.env_origins[0]).cpu().numpy()
    return np.array([math.cos(yaw) * d[0] + math.sin(yaw) * d[1], -math.sin(yaw) * d[0] + math.cos(yaw) * d[1], d[2]])

  def truth_tip(self) -> np.ndarray:
    """Fingertip in the pelvis-heading frame (scoring / diagnosis only)."""
    self.sync()
    b = self.world.m.body("robot/right_wrist_yaw_link").id
    return self.truth_rel(self.world.d.xpos[b] + self.world.d.xmat[b].reshape(3, 3) @ PR.TIP)

  def tip_miss(self) -> tuple[float, float]:
    """Fingertip from the button (scoring only): sideways distance and depth past the face, cm."""
    self.sync()
    b = self.world.m.body("robot/right_wrist_yaw_link").id
    tip = self.world.d.xpos[b] + self.world.d.xmat[b].reshape(3, 3) @ PR.TIP
    p, Rm = PR.button_frame(self.world.sc, self.world.button)
    v = Rm.T @ (tip - p)
    return round(100 * float(np.hypot(v[1], v[2])), 1), round(100 * float(v[0]), 1)

  def sync(self):
    d = self.ent.data
    root = d.root_link_pose_w[0].cpu().numpy().copy()
    root[:3] -= self.env.scene.env_origins[0].cpu().numpy()
    q = d.joint_pos[0].cpu().numpy()
    self.world.sync(root, dict(zip(self.ent.joint_names, q)), self.travel)

  def step(self, cmd=(0.0, 0.0, 0.0), waist=None):
    cmd_t = torch.tensor(cmd, dtype=torch.float32, device=self.env.device)
    self.twist.vel_command_b[0] = cmd_t
    if waist is not None:
      self.upper.command[0] = torch.tensor(waist, dtype=torch.float32, device=self.env.device)
    obs = self.venv.get_observations() if self.t == 0 else self.obs
    with torch.inference_mode():
      self.obs, _, dones, _ = self.venv.step(self.policy(obs))
    self.twist.vel_command_b[0] = cmd_t
    self.t += self.dt
    g = self.robot.gravity()
    self.down = self.down or bool(-g[2] / np.linalg.norm(g) < 0.5)
    self.fell = self.fell or bool(self.ent.data.projected_gravity_b[0, 2] > -0.35)  # scoring only
    dyaw = float(self.robot.gyro() @ (-g / np.linalg.norm(g))) * self.dt
    self.motion = (self.odom.update(self.robot.legs(), level_from(g), dyaw), dyaw)
    for mark in self.marks:
      mark.move(*self.motion, self.dt)
    self.travel = max(self.travel, float(self.panel.data.joint_pos[0, 0]))  # scoring and the lamp (world side)
    # scoring only: distance of the pelvis from the panel plane
    c, _, _, n = W.frame_of(self.world.sc)
    pel = self.ent.data.root_link_pos_w[0].cpu().numpy() - self.env.scene.env_origins[0].cpu().numpy()
    if float((pel - c) @ n) < self.min_gap:
      self.min_gap, self.min_gap_t = float((pel - c) @ n), self.t
    if self.frames is not None and round(self.t / self.dt) % 5 == 0:
      self.sync()
      self.frames.append(self.world.view(self.last_rgb, f"scene {self.world.sc['seed']}  t={self.t:4.1f}s  {self.note}"))

  def look(self):
    """(rgb, depth, waist, gravity) as measured at this instant."""
    self.sync()
    rgb, depth = self.world.frame(self.rng)
    self.last_rgb = rgb
    return rgb, depth, self.robot.waist(), self.robot.gravity()

  # ------------------------------------------------------------------ search

  def search(self):
    """Lean back and look; turn the waist, then the body, until something like a dial is seen. A panel seen only partly
    (too far for its gauge to be in view) is walked up to first."""
    walks = 0
    for _ in range(12):
      self.note = "searching"
      tall = None
      for waist in ((0.0, 0.0, -0.50), (0.35, 0.0, -0.50), (-0.35, 0.0, -0.50), (0.0, 0.0, -0.20)):
        for _ in range(int(1.1 / self.dt)):
          self.step(waist=waist)
          if self.down:
            return None
        rgb, depth, wq, g = self.look()
        for _ in range(int(LATENCY / self.dt)):
          self.step()
        m = measure(rgb, depth, wq, g, None)
        if m is not None:
          return Target(*m)
        if tall is None:
          tall = structure(depth, wq, g)
      if tall is not None and walks < 3 and np.linalg.norm(tall[:2]) > 1.7:
        walks += 1
        self.walk_to(tall, 1.5)
      else:
        for _ in range(int(1.6 / self.dt)):  # turn about 50 degrees
          self.step(cmd=(0.0, 0.0, 0.55), waist=(0.0, 0.0, -0.40))
      if self.down:
        return None
    return None

  def walk_to(self, point, stop, limit=10.0):
    """Walk towards a remembered point until ``stop`` metres from it (no camera on the way)."""
    self.note = "walking closer to look"
    mark = Target(point, np.array([1.0, 0.0]), 1.0)
    self.marks.append(mark)
    t0 = self.t
    while self.t - t0 < limit and not self.down and np.linalg.norm(mark.p[:2]) > stop:
      head = math.atan2(mark.p[1], mark.p[0])
      wz = float(np.clip(1.2 * head, -0.55, 0.55))
      self.step(cmd=(0.4 * max(math.cos(head), 0.0) ** 2, 0.0, wz), waist=(0.0, 0.0, -0.20))
    self.marks.remove(mark)

  # ------------------------------------------------------------------ approach

  def aim(self, target) -> tuple[float, float, float]:
    """Waist angles that point the camera at a remembered thing."""
    waist = self.robot.waist()
    cam = to_level(np.zeros(3), waist, self.robot.gravity())
    rel = target.p - cam
    depression = math.atan2(-rel[2], math.hypot(rel[0], rel[1]))
    pitch = float(np.clip(depression - CAM_DEPRESSION, -0.52, 0.10))
    yaw = float(np.clip(math.atan2(target.p[1], target.p[0]), -0.35, 0.35))
    return (yaw, 0.0, pitch)

  def goal(self, target, rel, stand, lateral):
    """Where the pelvis should be: ``stand`` in front of the thing at ``rel`` (right, up, out) from the gauge."""
    f = target.face
    right = np.array([-f[1], f[0]])  # to the right of a robot that faces the panel
    thing = target.p[:2] + right * rel[0] + f * rel[2]
    return thing + f * stand + right * lateral

  def approach(self, target, limit=60.0, rel=(0.0, 0.0, 0.0), stand=STAND_OFF, lateral=0.0, tol=0.08):
    start, pending, next_look, arrived, stopped = self.t, None, self.t, 0.0, False
    cmd = (0.0, 0.0, 0.0)
    target.age = 0.0  # time without seeing it counts from the start of this walk
    while self.t - start < limit and not self.down:
      goal = self.goal(target, rel, stand, lateral)
      psi = math.atan2(-target.face[1], -target.face[0])
      dist = float(np.linalg.norm(goal))
      if dist > 0.35:
        head = math.atan2(goal[1], goal[0])
        wz = float(np.clip(1.2 * head, -0.55, 0.55))
        vx = min(0.8 * dist, 0.45) * max(math.cos(head), 0.0) ** 2
        cmd = (vx if abs(head) < 1.2 else 0.0, 0.0, wz)
      elif dist > (1.5 if stopped else 1.0) * tol or abs(psi) > math.radians(12 if stopped else 9):
        v = np.clip(1.2 * goal, [-0.25, -0.2], [0.25, 0.2])
        speed = float(np.linalg.norm(v))
        if dist > 0.75 * tol and speed < 0.12:
          v = v * 0.12 / max(speed, 1e-6)  # the legs do not step for very small commands
        wz = float(np.clip(1.2 * psi, -0.4, 0.4))
        if abs(psi) > math.radians(6):
          wz = math.copysign(max(abs(wz), 0.18), wz)
        cmd = (float(v[0]), float(v[1]), wz)
      else:
        cmd = (0.0, 0.0, 0.0)
      stopped = dist <= 0.35 and cmd == (0.0, 0.0, 0.0)
      if np.linalg.norm(target.p[:2]) < stand - 0.1 and cmd[0] > 0:
        cmd = (0.0, cmd[1], cmd[2])
      arrived = arrived + self.dt if cmd == (0.0, 0.0, 0.0) and target.age < 1.5 else 0.0
      if arrived > 1.5:
        return True
      if target.age > 4.0:  # lost: stand, look straight at where it should be
        cmd = (0.0, 0.0, 0.0)
      if target.age > 8.0:
        return False
      self.note = f"walking: gauge {np.linalg.norm(target.p[:2]):.2f} m away"
      self.step(cmd=cmd, waist=self.aim(target))
      if pending is None and self.t >= next_look:
        frame = self.look()
        pending, next_look, moved = (frame, self.t + LATENCY), self.t + FRAME_PERIOD, []
      elif pending is not None:
        moved.append(self.motion)
        if self.t >= pending[1]:
          rgb, depth, wq, g = pending[0]
          m = measure(rgb, depth, wq, g, target)
          if self.log is not None:  # diagnosis only: estimate against truth
            self.log.append((round(self.t, 1), np.round(target.p[:2], 2).tolist(), self.truth_xy(),
                             None if m is None else np.round(m[0][:2], 2).tolist(), tuple(np.round(cmd, 2).tolist())))
          if m is not None:  # carry the old frame forward to now before using it
            late = Target(*m)
            for disp_, dyaw_ in moved:
              late.move(disp_, dyaw_, self.dt)
            target.update(late.p, late.face, m[2])
          pending = None
    return False

  # ------------------------------------------------------------------ reading

  def settle(self, waist, hold=0.6, limit=3.0):
    t0 = self.t
    cur = self.upper
    while self.t - t0 < limit:
      self.step(waist=waist)
      if float((cur.current[0] - cur.command[0]).abs().max()) < 0.01:
        break
    for _ in range(int(hold / self.dt)):
      self.step(waist=waist)

  def read(self, target, spec):
    """Look from several waist poses until two of them give the same value."""
    self.note = "reading"
    for _ in range(int(1.0 / self.dt)):
      self.step(waist=self.aim(target))
    yaw, _, pitch = self.aim(target)
    got, first, views, side = [], None, 0, 1.0
    offsets = [(0.0, 0.0, 0.0), (0.0, 0.26, 0.0), (0.0, -0.26, 0.0), (0.22, 0.0, 0.0), (-0.22, 0.0, 0.0),
               (0.0, 0.0, -0.15), (0.0, 0.0, 0.15), (0.22, 0.26, 0.0), (-0.22, -0.26, 0.0)]
    while offsets and views < 9 and not self.down:
      dy, dr, dp = offsets.pop(0)
      waist = (yaw + dy, side * dr, float(np.clip(pitch + dp, -0.52, 0.15)))
      self.settle(waist)
      rgb, depth, wq, g = self.look()
      views += 1
      r = G.read_gauge(rgb, depth, INTR, G.camera_up(wq, g), spec)
      for _ in range(int(LATENCY / self.dt)):
        self.step(waist=waist)
      if r is None:
        continue
      if np.linalg.norm(to_level(r["centre"], wq, g) - target.p) > 0.3:
        continue  # a different disc
      if views == 1:
        side = 1.0 if r.get("glare_right", 0.0) >= 0 else -1.0  # lean towards the reflection first
      if not G.accept(r):
        continue
      if first is None:
        first = r["value"]
      span = spec.vmax - spec.vmin
      match = [v for v in got if abs(v - r["value"]) <= AGREE * span]
      self.note = f"reading: view {views} gives {r['value']:.3g}"
      if match:
        value = 0.5 * (match[0] + r["value"])
        self.note = f"READ {value:.4g}"
        return value, first, views
      got.append(r["value"])
    self.note = "NOT SURE"
    return None, first, views


def button_rel(ep: Episode, target, layout) -> tuple[np.ndarray, bool]:
  """(right, up, out) of the button from the gauge: measured in the camera, the operator's layout as the prior."""
  prior = np.array([layout[0], layout[1], 0.01])
  for _ in range(int(0.6 / ep.dt)):
    ep.step(waist=ep.aim(target))
  rgb, depth, wq, g = ep.look()
  f = target.face
  right = np.array([-f[1], f[0]])
  best = None
  for c in PR.find_button(rgb, depth, INTR):
    d = to_level(c, wq, g) - target.p
    rel = np.array([d[:2] @ right, d[2], d[:2] @ f])
    gap = np.linalg.norm(rel[:2] - prior[:2])
    if gap < 0.05 and (best is None or gap < best[0]):
      best = (gap, rel)
  return (prior, False) if best is None else (best[1], True)


def locate(ep: Episode, guess: Target, gate):
  """Button face in the level frame from a fresh camera frame, or None."""
  rgb, depth, wq, g = ep.look()
  cands = [to_level(c, wq, g) for c in PR.find_button(rgb, depth, INTR)]
  z = getattr(guess, "height", guess.p[2])  # from the gauge and the operator's figure
  cands = [c for c in cands if np.linalg.norm(c - guess.p) < gate and abs(c[2] - z) < 0.06]
  best = min(cands, key=lambda c: np.linalg.norm(c - guess.p)) if cands else None
  then = guess.p.copy()
  for _ in range(int(LATENCY / ep.dt)):
    ep.step()
  return None if best is None else best + (guess.p - then)  # carried along over the processing time


def close_in(ep: Episode, mark: Target, tries=3) -> dict:
  """Small steps until the button is where the arm can press it: look at it, walk the difference by odometry."""
  ep.note = "stepping closer"
  steps, seen = 0, False
  for k in range(tries + 1):
    ep.settle(ep.aim(mark), hold=0.4, limit=2.0)
    xyz = locate(ep, mark, 0.12)
    if xyz is not None:
      mark.p, seen = xyz, True
    f = mark.face
    right = np.array([-f[1], f[0]])
    goal = mark.p[:2] + f * PR.STAND + right * PR.LATERAL  # where the pelvis should move to
    psi = math.atan2(-f[1], -f[0])
    out, side = float(goal @ f), float(goal @ right)
    # the legs cannot step less than ~8 cm, so stop as soon as the arm can do the rest
    if (-0.06 < out < 0.035 and abs(side) < 0.07 and abs(psi) < math.radians(25)) or k == tries or ep.down:
      break
    steps += 1
    if abs(psi) >= math.radians(25):  # face the panel first, then step
      t0 = ep.t
      while ep.t - t0 < 4.0 and not ep.down:
        psi = math.atan2(-mark.face[1], -mark.face[0])
        if abs(psi) < math.radians(10):
          break
        ep.step(cmd=(0.0, 0.0, math.copysign(0.4, psi)), waist=(0.0, 0.0, 0.0))
      continue
    t0, best = ep.t, 9.0
    while ep.t - t0 < 3.0 and not ep.down:
      # steer by where the goal is now: the robot turns while it steps
      goal = mark.p[:2] + mark.face * PR.STAND + np.array([-mark.face[1], mark.face[0]]) * PR.LATERAL
      d = float(np.linalg.norm(goal))
      psi = math.atan2(-mark.face[1], -mark.face[0])
      best = min(best, d)
      if ep.t - t0 > 0.5 and (d < 0.03 or d > best + 0.04):  # the legs need a moment to start
        break
      way = goal / max(d, 1e-6)
      wz = float(np.clip(1.2 * psi, -0.35, 0.35)) if abs(psi) > math.radians(6) else 0.0
      # waist straight while stepping (the legs follow commands badly when leaned back); look again when stopped
      ep.step(cmd=(0.16 * float(way[0]), 0.16 * float(way[1]), wz), waist=(0.0, 0.0, 0.0))
    for _ in range(int(0.6 / ep.dt)):
      ep.step(waist=(0.0, 0.0, 0.0))
  return {"steps": steps, "seen": seen, "left_out_side_cm": [round(100 * out, 1), round(100 * side, 1)],
          "heading_err_deg": round(math.degrees(psi))}


def press_button(ep: Episode, target, mark: Target) -> dict:
  """Point the right index finger at the button, push, come back; then look for the green lamp."""
  ik = PR.ArmIK()
  upper = ep.upper
  names = list(ep.ent.joint_names)
  ids = [names.index(n) for n in PR.ARM]
  rest = upper.arm_command[0, 7:].cpu().numpy().copy()  # hanging
  bias = ep.ent.data.encoder_bias[0, ids].cpu().numpy()
  integ = np.zeros(7)
  ep.note = "pressing"

  def measured_q():
    return ep.ent.data.joint_pos[0, ids].cpu().numpy() + bias + ep.rng.uniform(-0.005, 0.005, 7)

  def move(q_des, seconds, waist, gain=1.5):
    """Ramp the arm target; an integrator on the encoders removes the sag of the soft arm joints."""
    nonlocal integ
    start = upper.arm_command[0, 7:].cpu().numpy() - integ
    n = max(int(seconds / ep.dt), 1)
    for i in range(n):
      q = start + (q_des - start) * min((i + 1) / (0.8 * n), 1.0)
      if i > 0.5 * n:
        integ = np.clip(integ + gain * ep.dt * (q - measured_q()), -0.3, 0.3)
      upper.arm_command[0, 7:] = torch.tensor(q + integ, dtype=torch.float32, device=ep.env.device)
      ep.step(waist=waist)
      if ep.down:
        return

  hands = [n for n in names if "hand" in n]  # the order of upper.hand_command
  for joint, angle in zip(("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"), PR.POINT):
    upper.hand_command[0, hands.index(f"right_hand_{joint}_joint")] = angle
  waist = (0.0, 0.0, -0.2)  # leaned back a little: the arm reaches higher and the button stays in view
  ep.settle(ep.aim(mark), hold=0.3)
  xyz = locate(ep, mark, 0.12)
  seen = xyz is not None
  if seen:
    mark.p = xyz
  ep.settle(waist, hold=0.5)
  info = {"button_seen": seen, "button_xyz": np.round(mark.p, 3).tolist(),
          "button_err_cm": np.round(100 * (mark.p - ep.truth_rel(ep.button_world)), 1).tolist()}  # scoring only
  miss = []

  def solve(offset, q0=None):
    wq, g = ep.robot.waist(), ep.robot.gravity()
    axis = np.array([-mark.face[0], -mark.face[1], 0.0])
    return ik.solve(level_from(g), wq, mark.p - axis * offset, axis, q0)

  q_wp, e_wp, _ = solve(0.13)
  q_pre, e_pre, _ = solve(0.05, q_wp)
  _, e_in, a_in = solve(-PUSH, q_pre)
  info.update(ik_err_cm=round(100 * max(e_pre, e_in), 1), ik_axis_deg=round(math.degrees(a_in)))
  if max(e_pre, e_in) > 0.03:
    info["reason"] = "out of reach"
    return info
  # lift the hand out to the side first, so that it does not sweep into the panel
  q_side = rest.copy()
  q_side[0], q_side[1], q_side[3] = -0.35, -0.75, -0.1
  move(q_side, 1.0, waist)
  ep.settle(ep.aim(mark), hold=0.3)  # the arm has moved the robot: look again while the hand is still out of the way
  xyz = locate(ep, mark, 0.10)
  if xyz is not None:
    mark.p = xyz
  info["seen_side"] = xyz is not None
  ep.settle(waist, hold=0.3)
  q_wp, _, _ = solve(0.13, q_wp)
  q_pre, _, _ = solve(0.05, q_wp)
  move(q_wp, 1.2, waist)
  move(q_pre, 1.2, waist)
  xyz = locate(ep, mark, 0.05)  # once more from close by, if the hand does not hide it
  info["seen_again"] = xyz is not None
  if xyz is not None:
    mark.p = xyz
  last = q_pre
  for off, seconds in ((0.02, 0.6), (0.0, 0.6), (-0.025, 0.6), (-PUSH, 0.6), (-PUSH, 0.8)):  # the last: hold
    q, e_, _ = solve(off, last)
    if e_ < 0.03:
      last = q
    ep.note = "pressing: holding" if seconds > 0.7 else "pressing"
    move(last, seconds, waist, gain=2.5)
    miss.append(ep.tip_miss())
    if ep.log is not None:  # diagnosis only
      wq, g = ep.robot.waist(), ep.robot.gravity()
      tip = ik.tip(level_from(g), wq, measured_q())
      true_tip = ep.truth_tip()
      print("WP", off, "ik_err", round(100 * e_, 1), "track", np.round(measured_q() - last, 2).tolist(),
            "model tip-button", np.round(100 * (tip - mark.p), 1).tolist(),
            "true tip-button", np.round(100 * (true_tip - ep.truth_rel(ep.button_world)), 1).tolist(),
            "model tip err", np.round(100 * (tip - true_tip), 1).tolist(),
            "mark err", np.round(100 * (mark.p - ep.truth_rel(ep.button_world)), 1).tolist(),
            "pelvis-button true", np.round(100 * ep.truth_rel(ep.button_world), 1).tolist())
    if ep.down:
      return info
  info["true_side_miss_cm"], info["true_depth_cm"] = miss[-1]  # scoring only
  info["true_path_cm"] = miss
  info["button_err_end_cm"] = np.round(100 * (mark.p - ep.truth_rel(ep.button_world)), 1).tolist()  # scoring only
  wq, g = ep.robot.waist(), ep.robot.gravity()
  axis = np.array([-mark.face[0], -mark.face[1], 0.0])
  info["tip_short_cm"] = round(100 * float((mark.p + axis * PUSH - ik.tip(level_from(g), wq, measured_q())) @ axis), 1)
  move(q_pre, 0.8, waist)
  move(q_wp, 1.0, waist)
  integ[:] = 0.0
  move(q_side, 1.0, waist)
  move(rest, 1.0, waist)
  # did the lamp switch on? look at the panel again
  ep.note = "checking the lamp"
  for _ in range(int(1.2 / ep.dt)):
    ep.step(waist=ep.aim(mark))
  rgb, depth, wq, g = ep.look()
  buttons = [b for b in (to_level(c, wq, g) for c in PR.find_button(rgb, depth, INTR)) if np.linalg.norm(b - mark.p) < 0.3]
  lamps = [to_level(c, wq, g) for c in PR.lamp_green(rgb, depth, INTR)]
  if buttons:  # the lamp sits just above its button
    info["lamp_seen"] = any(np.linalg.norm(c[:2] - b[:2]) < 0.06 and 0.02 < c[2] - b[2] < 0.10 for c in lamps for b in buttons)
  else:
    info["lamp_seen"] = any(np.linalg.norm(c - mark.p) < 0.13 for c in lamps)
  ep.note = "button pressed, lamp on" if info["lamp_seen"] else "lamp not seen"
  for _ in range(int(1.0 / ep.dt)):
    ep.step(waist=ep.aim(target))
  return info


def make_scene(seed: int, press: bool = False) -> tuple[dict, np.ndarray, float]:
  """World side: a harder gauge of step 45, placed further away, and the robot's starting pose."""
  sc = W.sample(seed, hard=True)
  r = np.random.default_rng(seed + 23)
  sc["dist"] = float(r.uniform(1.6, 3.0))
  sc["side"] = float(r.uniform(-0.5, 0.5))
  sc["height"] = float(r.uniform(1.00, 1.12) if press else r.uniform(0.55, 1.10))
  sc["yaw"] = float(np.radians(r.uniform(-20, 20)))
  return sc, np.array([0.0, 0.0]), float(np.radians(r.uniform(-35, 35)))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True)
  ap.add_argument("--checkpoint", default=None)
  ap.add_argument("--episodes", type=int, default=10)
  ap.add_argument("--seed", type=int, default=60000)
  ap.add_argument("--video", type=int, default=0, help="record the first N episodes")
  ap.add_argument("--video-dir", default="output/video")
  ap.add_argument("--name", default="inspect_round")
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--press", action="store_true", help="goal C: after reading, press the button next to the gauge")
  a = ap.parse_args()
  torch.set_num_threads(2)
  run = Path(a.run)
  ckpt = Path(a.checkpoint) if a.checkpoint else max(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
  if not ckpt.exists():
    ckpt = run / ckpt

  cfg = make_walk_cfg()
  cfg.scene.num_envs = 1
  cfg.scene.entities["panel"] = EntityCfg(spec_fn=PR.physics_spec)
  cfg.terminations.pop("time_out")
  cfg.terminations.pop("fell_over")  # no automatic reset: the robot has to notice by itself
  cfg.events.pop("push_robot")
  twist = cfg.commands["twist"]
  twist.heading_command, twist.rel_standing_envs, twist.rel_heading_envs, twist.rel_forward_envs = False, 0.0, 0.0, 0.0
  twist.resampling_time_range = (1e9, 1e9)
  twist.debug_vis = False
  twist.ranges.heading = None
  cfg.seed = a.seed
  env = ManagerBasedRlEnv(cfg, device=a.device)
  venv = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(venv, asdict(load_rl_cfg("G1-Dex3-Walk")), device=a.device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=a.device)
  policy = runner.get_inference_policy(device=a.device)

  out = ROOT / "output/inspect/rounds"
  out.mkdir(parents=True, exist_ok=True)
  res, video = [], []
  guard = torch.inference_mode()
  guard.__enter__()  # one mode for the whole run: the simulator's delay buffers are reset in place
  for i in range(a.episodes):
    seed = a.seed + i
    sc, xy, yaw = make_scene(seed, a.press)
    world = World(sc, out / "tmp" / a.name)  # one folder per process: they write the gauge face there
    env.reset(seed=seed)
    ent = env.scene["robot"]
    pose = ent.data.default_root_state[0:1, :7].clone()
    pose[0, :2] = torch.tensor(xy, dtype=torch.float32, device=env.device) + env.scene.env_origins[0, :2]
    pose[0, 3:7] = torch.tensor([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)], dtype=torch.float32, device=env.device)
    ent.write_root_link_pose_to_sim(pose)
    ent.write_root_link_velocity_to_sim(torch.zeros(1, 6, device=env.device))
    p_btn, R_btn = PR.button_frame(sc, world.button)
    q_btn = np.zeros(4)
    mujoco.mju_mat2Quat(q_btn, R_btn.flatten())
    mocap = torch.tensor([[*p_btn, *q_btn]], dtype=torch.float32, device=env.device)
    mocap[0, :3] += env.scene.env_origins[0]
    env.scene["panel"].write_mocap_pose_to_sim(mocap)
    env.sim.forward()
    ep = Episode(env, venv, policy, world, seed, i < a.video)
    ep.log = [] if a.name.startswith("debug") else None
    ep.sync()
    for side in (0, 7):  # arms hang down: bent forearms would meet the panel before the body does
      ep.upper.arm_command[0, side + 3] = 1.45
    for _ in range(int(1.0 / ep.dt)):
      ep.step(waist=(0.0, 0.0, 0.0))
    vmin, vmax, start, sweep = sc["spec"]
    spec = G.GaugeSpec(vmin, vmax, start, sweep)
    rec = {"seed": seed, "glare": sc["glare"], "dark": sc["style"]["dark"], "start_dist": sc["dist"],
           "height": sc["height"], "found": False, "arrived": False, "value": None, "err": None, "first_err": None,
           "views": 0, "stand_dist": None}
    ep.button_world = PR.button_frame(sc, world.button)[0]
    target = ep.search()
    rec["found"] = target is not None
    if target is not None:
      ep.marks.append(target)
      rec["arrived"] = bool(ep.approach(target))
      # world side: the lamp is placed where it disturbs the first reading most
      ep.sync()
      if sc["glare"]:
        world.lamp_from_here()
      c = W.frame_of(sc)[0]
      pel = ent.data.root_link_pos_w[0].cpu().numpy() - env.scene.env_origins[0].cpu().numpy()
      rec["stand_dist"] = float(np.linalg.norm((c - pel)[:2]))
      if not ep.down:
        value, first, views = ep.read(target, spec)
        rec["views"] = views
        if value is not None:
          rec["value"], rec["err"] = value, (value - sc["value"]) / (vmax - vmin)
        if first is not None:
          rec["first_err"] = (first - sc["value"]) / (vmax - vmin)
    if a.press and target is not None and not ep.down:
      rec["travel_before_mm"] = round(1000 * ep.travel, 1)  # > 0: something touched the button too early
      given = np.asarray(world.button) + np.random.default_rng(seed + 47).uniform(-0.02, 0.02, 2)  # operator's figure
      rel, seen = button_rel(ep, target, given)
      ep.note = "walking to the button"
      ok = ep.approach(target, rel=rel, stand=PR.STAND, lateral=PR.LATERAL, tol=0.06, limit=40.0)
      g_ = ep.goal(target, rel, PR.STAND, PR.LATERAL)
      rec["button_walk"] = {"rel": np.round(rel, 3).tolist(), "measured": bool(seen), "goal_left_cm": np.round(100 * g_).tolist(),
                            "age_s": round(target.age, 1), "gauge_xy": np.round(target.p[:2], 2).tolist()}
      rec["at_button"] = bool(ok)
      if not ep.down:
        right = np.array([-target.face[1], target.face[0]])
        mark = Target(target.p + np.array([*(right * rel[0] + target.face * rel[2]), rel[1]]), target.face, 1.0)
        ep.marks.append(mark)
        mark.height = float(mark.p[2])
        rec["close_in"] = close_in(ep, mark)
      if not ep.down:
        rec["press"] = press_button(ep, target, mark)
        rec["attempts"] = 1
        if not rec["press"].get("lamp_seen") and not ep.down:  # the camera says the lamp is not on: once more
          rec["first_press"] = rec["press"]
          rec["close_in"] = close_in(ep, mark)
          rec["press"] = press_button(ep, target, mark)
          rec["attempts"] = 2
      rec["travel_mm"] = round(1000 * ep.travel, 1)
      rec["pressed"] = bool(ep.travel >= PR.PRESSED)
    for line in (ep.log or [])[::4]:
      print("LOG", line)
    rec.update(fell=ep.fell, stopped_on_tilt=ep.down, time_s=round(ep.t, 1), min_gap=round(ep.min_gap, 3), min_gap_t=round(ep.min_gap_t, 1))
    res.append(rec)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    if ep.frames:
      video += ep.frames + [ep.frames[-1]] * 15
    (out / f"{a.name}.json").write_text(json.dumps({"checkpoint": str(ckpt), "episodes": res}, indent=1))

  n = len(res)
  err = [abs(r["err"]) for r in res if r["err"] is not None]
  summary = (f"{n} rounds: gauge found {sum(r['found'] for r in res)}, stopped in front {sum(r['arrived'] for r in res)},"
             f" read {len(err)} ({sum(e > 0.02 for e in err)} wrong), fell {sum(r['fell'] for r in res)},"
             f" median time {np.median([r['time_s'] for r in res]):.0f} s,"
             f" closest pelvis-panel {min(r['min_gap'] for r in res):.2f} m")
  if a.press:
    pr = [r for r in res if "pressed" in r]
    summary += (f"; button pressed {sum(r['pressed'] for r in pr)} of {n}, lamp confirmed by camera "
                f"{sum(bool(r.get('press', {}).get('lamp_seen')) for r in pr)}, false confirmations "
                f"{sum(bool(r.get('press', {}).get('lamp_seen')) and not r['pressed'] for r in pr)}")
  print(summary)
  data = json.loads((out / f"{a.name}.json").read_text())
  data["summary"] = summary
  (out / f"{a.name}.json").write_text(json.dumps(data, indent=1))
  if video:
    import imageio

    path = ROOT / a.video_dir / f"{a.name}_mujoco.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, video, fps=20, macro_block_size=1)  # 10 Hz frames: twice real time
    print("video", path)


if __name__ == "__main__":
  main()
