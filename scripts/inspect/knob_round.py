"""Goal C, second step, whole round: find the gauge, walk up, read it, then turn the selector switch next to it.

  uv run python scripts/inspect/knob_round.py --run logs/rsl_rl/g1_walk/<walk> --stand logs/rsl_rl/g1_walk/<stand>
  ... --aligned --attempts 1     # skip the gauge and the walk: the robot starts standing at the switch

The walking and reading are those of approach.py (left unchanged: its results are tied to its checksum); this file adds
the switch (knob.py) and a standing controller for the hand work. The robot gets the same sensors as there and the
operator's figures: where the switch is relative to the gauge (+-2 cm) and which position is wanted. The simulator only
builds the world, runs the physics and scores. With --aligned the world also places the robot (a test set-up); what the
robot then does uses its own sensors only. Every attempt is recorded (output/inspect/knob/traj, incl. truth for
offline scoring).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import approach as A  # noqa: E402  (sets up headless rendering)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mjlab.entity import EntityCfg  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_rl_cfg  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import knob as K  # noqa: E402

PR, W, S, RM, R, G, P = A.PR, A.W, A.S, A.RM, A.R, A.G, A.P
INTR = A.INTR
WAIST = (0.0, 0.0, -0.2)  # leaned back a little: the arm reaches higher and the switch stays in view
PR.STAND, PR.LATERAL = K.STAND, K.LATERAL  # the working pose in front of the switch


class KnobWorld(A.World):
  def __init__(self, sc: dict, tmp: Path):
    tmp.mkdir(parents=True, exist_ok=True)
    W.face_png(sc).save(tmp / "face.png")
    self.sc = sc
    self.job = {"scene": sc, "meshes": W.build(sc, "face.png"), "lamp": None}
    xml = RM.model_xml(self.job, S.W, S.H, S.FOVY).replace('<camera name="cam"', '<camera name="unused"')
    spec = mujoco.MjSpec.from_string(xml, assets={"face.png": (tmp / "face.png").read_bytes()})
    self.button = PR.button_layout(sc["seed"])  # where the switch sits relative to the gauge
    K.add_visuals(spec, sc, self.button)
    robot = R.get_spec()
    K.add_sleeves(robot)
    frame = spec.worldbody.add_frame()
    spec.attach(robot, frame=frame, prefix="robot/")
    spec.visual.global_.offwidth, spec.visual.global_.offheight = S.W, S.H
    self.m = spec.compile()
    self.d = mujoco.MjData(self.m)
    self.cam = self.m.camera("robot/d435").id
    r = np.random.default_rng(sc["seed"] + 41)  # mounting / calibration error the robot does not know about
    self.m.cam_pos[self.cam] += r.uniform(-0.005, 0.005, 3)
    tilt = r.uniform(-0.012, 0.012, 3)
    dq, q = np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(dq, tilt / np.linalg.norm(tilt), float(np.linalg.norm(tilt)))
    mujoco.mju_mulQuat(q, self.m.cam_quat[self.cam].copy(), dq)
    self.m.cam_quat[self.cam] = q
    self.opt = mujoco.MjvOption()
    self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    self.ren = mujoco.Renderer(self.m, S.H, S.W)
    self.third = mujoco.Renderer(self.m, 480, 640)
    _, Rm = PR.button_frame(sc, self.button)
    self.q_panel = np.zeros(4)
    mujoco.mju_mat2Quat(self.q_panel, Rm.flatten())

  def sync(self, root_pose, joint_pos: dict, angle_deg: float = 0.0):
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, self.q_panel, K.lever_quat(angle_deg))
    self.d.mocap_quat[0] = q
    self.d.qpos[self.m.joint("robot/floating_base_joint").qposadr[0]:][:7] = root_pose
    for name, v in joint_pos.items():
      self.d.qpos[self.m.joint("robot/" + name).qposadr[0]] = v
    mujoco.mj_forward(self.m, self.d)

  def view(self, inset=None, text=""):
    cam = mujoco.MjvCamera()
    c = W.frame_of(self.sc)[0]
    cam.lookat[:] = 0.5 * (self.d.body("robot/pelvis").xpos + c)
    cam.distance, cam.azimuth, cam.elevation = 2.6, 55.0, -15.0
    if "switch:" in text:  # close-up from the robot's right side, a little behind it
      _, right, _, n = W.frame_of(self.sc)
      at = PR.button_frame(self.sc, self.button)[0]
      off = 0.75 * right + 0.65 * n
      cam.lookat[:] = at + 0.06 * n
      cam.distance, cam.azimuth, cam.elevation = 0.85, math.degrees(math.atan2(-off[1], -off[0])), -24.0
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


class KnobEpisode(A.Episode):
  standing = False  # True: the standing controller drives the legs (hand work)
  height = None  # pelvis above the lower sole (leg encoders)
  legs_seen: list = []
  psi = 0.0

  def __init__(self, env, venv, walk, stand, world, seed: int, video: bool):
    super().__init__(env, venv, lambda obs: (stand if self.standing else walk)(obs), world, seed, video)

  def angle(self) -> float:
    """Lever angle, deg (physics; for the world and the score only)."""
    return math.degrees(float(self.panel.data.joint_pos[0, 0]))

  def sync(self):
    d = self.ent.data
    root = d.root_link_pose_w[0].cpu().numpy().copy()
    root[:3] -= self.env.scene.env_origins[0].cpu().numpy()
    q = d.joint_pos[0].cpu().numpy()
    self.world.sync(root, dict(zip(self.ent.joint_names, q)), self.angle())

  def step(self, cmd=(0.0, 0.0, 0.0), waist=None):
    # world side: the snap-in torque of the switch
    self.env.sim.data.qfrc_applied[0, self.lever_dof] = K.detent_torque(float(self.panel.data.joint_pos[0, 0]))
    super().step(cmd, waist)
    self.legs_seen = (self.legs_seen + [self.robot.legs()])[-5:]  # the last 0.1 s, averaged against encoder noise
    self.psi += self.motion[1]  # heading from the gyro
    # the odometry follows horizontal motion only: when the knees give, remembered things are higher relative to the
    # pelvis than before
    h = -min(foot[2] for foot in self.odom.prev)
    if self.height is not None:
      for mark in self.marks:
        mark.p[2] -= h - self.height
        if hasattr(mark, "height"):
          mark.height -= h - self.height
    self.height = h


def truth_pinch_world(ep):
  """True pinch point between the jaws in the world frame (scoring only)."""
  ep.sync()
  b = ep.world.m.body("robot/right_wrist_yaw_link").id
  return ep.world.d.xpos[b] + ep.world.d.xmat[b].reshape(3, 3) @ K.PINCH


class Feet:
  """A thing the robot remembers while it stands: fixed relative to its feet. The leg encoders say where it is from the
  pelvis; odometry, which carries the noise of the tilt estimate down the length of the legs, moved a remembered switch
  by centimetres and the arm followed it. The standing controller pivots its feet on the spot: the gyro sees that (the
  pelvis turned more than the legs account for) and the remembered thing is turned back by as much."""

  def __init__(self, ep, mark):
    self.ep, self.mark = ep, mark
    self.x, self.n, self.yaw = None, None, 0.0

  def _feet(self, q_leg):
    """(rotation, position) of both feet in the pelvis frame."""
    od = self.ep.odom
    d, m = od.d, od.m
    d.qpos[:] = m.qpos0
    d.qpos[:3] = 0.0
    d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    d.qpos[od.adr] = q_leg
    mujoco.mj_kinematics(m, d)
    return [(d.xmat[b].reshape(3, 3).copy(), d.xpos[b].copy()) for b in od.feet]

  def now(self):
    """(leg angles, how far the feet point from the gyro's zero) as measured now."""
    q = np.mean(self.ep.legs_seen, axis=0)
    rel = [math.atan2(R[0, 1], R[0, 0]) for R, _ in self._feet(q)]  # the pelvis' heading seen from each foot
    return q, self.ep.psi - float(np.mean(rel))

  def _turned(self, feet, vector_or_point, angle, point):
    """Rotate about the feet's own up axis (through the middle between them for a point)."""
    up = np.mean([R[:, 2] for R, _ in feet], axis=0)
    up /= np.linalg.norm(up)
    mid = np.mean([t for _, t in feet], axis=0) if point else np.zeros(3)
    v = vector_or_point - mid
    return mid + v * math.cos(angle) + np.cross(up, v) * math.sin(angle) + up * (up @ v) * (1 - math.cos(angle))

  def _where(self, q_leg, yaw):
    """The remembered point and direction in the pelvis frame for legs ``q_leg`` and feet pointing ``yaw``."""
    feet = self._feet(q_leg)
    p = np.mean([R @ x + t for (R, t), x in zip(feet, self.x)], axis=0)
    n = np.mean([R @ x for (R, _), x in zip(feet, self.n)], axis=0)
    back = -(yaw - self.yaw)
    return self._turned(feet, p, back, True), self._turned(feet, n / np.linalg.norm(n), back, False)

  def take(self, p, n, then, level, gain=1.0):
    """Note that the thing was at ``p`` facing ``n`` (level frame) when ``then`` = now() and the tilt ``level``."""
    q_leg, yaw = then
    pp, nn = level.T @ p, level.T @ n
    if self.x is not None and gain < 1.0:
      p_old, n_old = self._where(q_leg, yaw)
      pp, nn = p_old + gain * (pp - p_old), n_old + gain * (nn - n_old)
    feet = self._feet(q_leg)
    self.x = [R.T @ (pp - t) for R, t in feet]
    self.n = [R.T @ nn for R, _ in feet]
    self.yaw = yaw

  def put(self, level):
    """Set the mark from where the feet are now (level frame for the tilt reading ``level``)."""
    p, n = self._where(*self.now())
    self.mark.p, n = level @ p, level @ n
    n /= np.linalg.norm(n)
    self.mark.face = n[:2] / np.linalg.norm(n[:2])
    self.mark.pitch = math.asin(float(np.clip(n[2], -0.4, 0.4)))


def normal_of(n_opt, wq, g) -> np.ndarray:
  """The direction a surface faces (level frame), from its normal in the camera."""
  n = A.level_from(g) @ (P.optical_to_pelvis_rotation(torch.as_tensor(wq, dtype=torch.float32)[None])[0].numpy() @ n_opt)
  return n / np.linalg.norm(n)


def turn_to(mark, n, gain=0.7):
  """The depth camera sees which way the panel faces and how it is tilted: better than the gyro's memory of it."""
  f = mark.face + gain * (n[:2] / np.linalg.norm(n[:2]) - mark.face)
  mark.face = f / np.linalg.norm(f)
  pitch = math.asin(float(np.clip(n[2], -0.4, 0.4)))
  mark.pitch = pitch if not hasattr(mark, "pitch") else mark.pitch + gain * (pitch - mark.pitch)


def normal(mark) -> np.ndarray:
  p = getattr(mark, "pitch", 0.0)
  return np.array([mark.face[0] * math.cos(p), mark.face[1] * math.cos(p), math.sin(p)])


def see_switch(ep, guess, gate, frame=None):
  """(centre in the level frame, lever angle or None, plate pixels, plate normal) from a camera frame, or None."""
  rgb, depth, wq, g = ep.look() if frame is None else frame
  best = None
  for c_opt, n_opt, yx in K.find_switch(rgb, depth, INTR):
    p = A.to_level(c_opt, wq, g)
    gap = np.linalg.norm(p - guess.p)
    z = getattr(guess, "height", guess.p[2])
    if gap < gate and abs(p[2] - z) < 0.06 and (best is None or gap < best[0]):
      up = G.camera_up(wq, g)
      ang = K.lever_angle(rgb, depth, INTR, c_opt, n_opt, yx, up)
      best = (gap, p, ang, len(yx), normal_of(n_opt, wq, g))
  if frame is not None:
    return None if best is None else best[1:]
  then = guess.p.copy()
  for _ in range(int(A.LATENCY / ep.dt)):
    ep.step()
  if best is None:
    return None
  return best[1] + (guess.p - then), best[2], best[3], best[4]


def locate(ep, guess, gate):  # used by approach.close_in in place of the button finder
  s = see_switch(ep, guess, gate)
  return None if s is None else s[0]


A.locate = locate

_find_dials = A.find_dials


def find_dials(rgb, depth, near=(0.04, 0.095)):
  """The gauge finder, without the switch plate: it is gauge-sized, and close up it would be taken for the gauge."""
  fx, fy, cx, cy = INTR
  is_yellow = K.yellow(rgb)
  out = []
  for cand in _find_dials(rgb, depth, near):
    _, c, _, radius = cand
    u, v, r = c[0] / c[2] * fx + cx, c[1] / c[2] * fy + cy, max(radius / c[2] * fx, 3.0)
    box = is_yellow[max(int(v - r), 0):int(v + r) + 1, max(int(u - r), 0):int(u + r) + 1]
    if box.size and box.mean() < 0.2:
      out.append(cand)
  return out


A.find_dials = find_dials


def switch_rel(ep, target, layout):
  """(right, up, out) of the switch from the gauge: measured in the camera, the operator's figure as the prior."""
  prior = np.array([layout[0], layout[1], 0.01])
  for _ in range(int(0.6 / ep.dt)):
    ep.step(waist=ep.aim(target))
  rgb, depth, wq, g = ep.look()
  f = target.face
  right = np.array([-f[1], f[0]])
  best = None
  for c, _, _ in K.find_switch(rgb, depth, INTR):
    d = A.to_level(c, wq, g) - target.p
    rel = np.array([d[:2] @ right, d[2], d[:2] @ f])
    gap = np.linalg.norm(rel[:2] - prior[:2])
    if gap < 0.06 and (best is None or gap < best[0]):
      best = (gap, rel)
  return (prior, False) if best is None else (best[1], True)


def askew(mark) -> float:
  return math.atan2(-mark.face[1], -mark.face[0])


def square_up(ep: KnobEpisode, mark, limit=14.0) -> dict:
  """Walk to the working pose in front of the switch: position and heading together, closed on odometry; look again at
  the switch after each move. The camera must have it in view, and the arm must reach it, when the arm works."""
  def errors():
    f = mark.face
    right = np.array([-f[1], f[0]])
    gap = mark.p[:2] + f * PR.STAND + right * PR.LATERAL  # how the pelvis has to move
    return gap, float(gap @ f), float(gap @ right), askew(mark)

  def done(out, side, psi):
    return -0.035 < out < 0.035 and abs(side) < 0.04 and abs(psi) < math.radians(8)

  moves = 0
  for _ in range(4):
    ep.settle(ep.aim(mark), hold=0.4, limit=2.0)
    view = see_switch(ep, mark, 0.2)
    if view is not None:
      mark.p = view[0]
      turn_to(mark, view[3])
    gap, out, side, psi = errors()
    if done(out, side, psi) or ep.down:
      break
    moves += 1
    ep.note = "stepping to the switch"
    t0 = ep.t
    while ep.t - t0 < limit and not ep.down:
      gap, out, side, psi = errors()
      if -0.022 < out < 0.022 and abs(side) < 0.028 and abs(psi) < math.radians(5):
        break
      v = np.clip(1.5 * gap, -0.2, 0.2) if np.linalg.norm(gap) > 0.025 else np.zeros(2)
      speed = float(np.linalg.norm(v))
      if 0 < speed < 0.13:  # the legs do not step for very small commands
        v = v * 0.13 / speed
      wz = math.copysign(float(np.clip(1.5 * abs(psi), 0.25, 0.5)), psi) if abs(psi) > math.radians(5) else 0.0
      ep.step(cmd=(float(v[0]), float(v[1]), wz), waist=(0.0, 0.0, 0.0))
    for _ in range(int(0.8 / ep.dt)):
      ep.step(waist=(0.0, 0.0, 0.0))
  gap, out, side, psi = errors()
  return {"moves": moves, "left_out_side_cm": [round(100 * out, 1), round(100 * side, 1)],
          "askew_deg": round(math.degrees(psi))}


def turn_switch(ep: KnobEpisode, mark, goal: float, record: Path) -> dict:
  """Turn the lever to ``goal`` (deg): read it, bring the open hand round it in steps, looking at switch and hand
  together at each one, pinch it, turn, withdraw and read it again."""
  ik = K.KnobIK()
  upper = ep.upper
  names = list(ep.ent.joint_names)
  ids = [names.index(n) for n in PR.ARM]
  hands = [n for n in names if "hand" in n]  # the order of upper.hand_command
  finger = [hands.index(f"right_hand_{j}_joint") for j in K.HAND_JOINTS]
  finger_ids = [names.index(f"right_hand_{j}_joint") for j in K.HAND_JOINTS]
  rest = upper.arm_command[0, 7:].cpu().numpy().copy()  # hanging
  bias = ep.ent.data.encoder_bias[0, ids].cpu().numpy()  # the encoders' own offset, part of what they read
  integ, ff = np.zeros(7), np.zeros(7)  # integrator and gravity compensation now in the arm command
  corr = np.zeros(3)  # what the camera says the arm is off by
  info = {"goal": goal}
  # turned towards the switch and leaned back, less for a low one (same search as the standing spot)
  waist_to = (-0.25, 0.0, -0.4 if mark.p[2] >= 0.28 else -0.3)
  now = {"q": rest.copy(), "out": K.PRE_OUT, "phi": 0.0, "gamma": 0.0, "lean": 0.6, "e": 0.0, "r": 0.0, "ok": True, "plan_yaw": None,
         "step": np.zeros(7), "left": 0}
  rows, rejected = [], []
  p_sw, R_sw = PR.button_frame(ep.world.sc, ep.world.button)  # scoring only

  feet = Feet(ep, mark)

  def anchor(gain=1.0):
    """The mark has just been set or corrected from a picture taken now: remember it relative to the feet."""
    feet.take(mark.p, normal(mark), feet.now(), A.level_from(ep.robot.gravity()), gain)

  def recall():
    if feet.x is not None:
      feet.put(A.level_from(ep.robot.gravity()))

  def measured_q():
    return ep.ent.data.joint_pos[0, ids].cpu().numpy() + bias + ep.rng.uniform(-0.005, 0.005, 7)

  def command(q):
    upper.arm_command[0, 7:] = torch.tensor(q + integ + ff, dtype=torch.float32, device=ep.env.device)

  def true_hand():  # scoring only: (right, out, up) of the pinch point from the true switch, hand rotation
    ep.sync()
    b = ep.world.m.body("robot/right_wrist_yaw_link").id
    R_h = ep.world.d.xmat[b].reshape(3, 3).copy()
    v = ep.world.d.xpos[b] + R_h @ K.PINCH - p_sw
    return np.array([-v @ R_sw[:, 1], -v @ R_sw[:, 0], v @ R_sw[:, 2]]), R_h

  def relative_error():  # scoring only: (ahead, left, up) by which switch-minus-fingertip as the robot has it is off (cm)
    ep.sync()
    b = ep.world.m.body("robot/right_wrist_yaw_link").id
    tip = ep.world.d.xpos[b] + ep.world.d.xmat[b].reshape(3, 3) @ K.BAR_TIP
    believed = ik.points(A.level_from(ep.robot.gravity()), ep.robot.waist(), measured_q(), K.BAR_TIP)[0] - corr
    return np.round(100 * ((mark.p - ep.truth_rel(p_sw)) - (believed - ep.truth_rel(tip))), 1).tolist()

  def note_row(phase):  # recording for offline diagnosis; draws no sensor noise
    d = ep.ent.data
    rel, _ = true_hand()
    rows.append((phase, ep.t, now["out"], now["phi"], now["e"], now["r"], now["ok"], now["q"].copy(),
                 d.joint_pos[0, ids].cpu().numpy() + bias, upper.hand_command[0, finger].cpu().numpy().copy(),
                 d.joint_pos[0, finger_ids].cpu().numpy().copy(), mark.p.copy(), corr.copy(), getattr(mark, "pitch", 0.0),
                 rel, ep.angle(), d.root_link_pos_w[0].cpu().numpy() - ep.env.scene.env_origins[0].cpu().numpy(),
                 integ.copy(), ff.copy(), ep.truth_rel(p_sw), d.root_link_quat_w[0].cpu().numpy().copy(),
                 ep.env.sim.data.qpos[0].cpu().numpy().copy(), ep.psi, 0.0 if feet.x is None else feet.now()[1]))

  def waist_now():
    """The planned waist, turned back by as much as the feet have turned since the plan was made."""
    if now["plan_yaw"] is None:
      return waist_to
    yaw = waist_to[0] - (feet.now()[1] - now["plan_yaw"])
    return (float(np.clip(yaw, -0.5, 0.35)), waist_to[1], waist_to[2])

  def tick(phase):
    if now["left"] > 0:  # a step of the servo, spread over the ticks until the next one: no 10 Hz jerks on a soft arm
      now["q"] = now["q"] + now["step"]
      now["left"] -= 1
    command(now["q"])
    ep.step(waist=waist_now())
    recall()
    note_row(phase)

  def move(q_des, seconds, phase, comp=True):
    """Ramp the arm in joint space (away from the panel), slowly enough for every joint to keep up, then let it rest."""
    nonlocal integ, ff
    now["left"] = 0
    start = upper.arm_command[0, 7:].cpu().numpy() - integ - ff
    seconds = max(seconds, float(np.abs(q_des - start).max()) / 0.6 / 0.8)
    n = max(int(seconds / ep.dt), 1)
    for i in range(n):
      q = start + (q_des - start) * min((i + 1) / (0.8 * n), 1.0)
      if i > 0.5 * n:
        integ = np.clip(integ + 2.0 * ep.dt * (q - measured_q()), -0.2, 0.2)
      if i % 5 == 0:
        ff = ik.sag(A.level_from(ep.robot.gravity()), ep.robot.waist(), q) if comp else np.zeros(7)
      now["q"] = q
      tick(phase)
      if ep.down:
        return
    for _ in range(int(0.6 / ep.dt)):
      tick(phase)

  def hand_pose(out, phi, lay=None):
    """Pinch point (level frame) and wrist rotation with the bar finger ``phi`` m along its stroke, tip ``out`` from the
    plate. ``lay``: (slope, lean) of the bar, else the planned one."""
    gamma, lean = lay or (now["gamma"], now["lean"])
    p, R_des = K.push_pose(normal(mark), way, gamma, lean, phi, out, ik.offset)
    return mark.p + p, R_des

  def solve(out, phi, q0=None):
    target, R_des = hand_pose(out, phi)
    return ik.pose(A.level_from(ep.robot.gravity()), ep.robot.waist(), target + corr, R_des, q0)

  def planned(out, phi):
    """The arm shape the plan had for (out, phi): the solver starts there, so it stays with the planned posture."""
    way_in, sweep, phis = now["path"]
    at_out = [np.interp(out, np.linspace(K.PUSH_OUT, K.PRE_OUT, len(way_in)), way_in[:, j]) for j in range(7)]
    at_phi = [np.interp(phi, phis, sweep[:, j]) for j in range(7)]
    return np.array(at_phi) + np.array(at_out) - way_in[0]

  def servo(out, phi, loose=False):
    """One step of the arm towards (out, phi). The command moves at a limited speed towards the arm shape that does it;
    a shape that misses the target or is far from the present one is refused. True only when the command has arrived:
    the caller does not count a movement as done before that. ``loose``: in contact with the lever, where the arm gives
    way anyhow, so a less exact arm shape will do."""
    pos, rot = (0.02, 0.2) if loose else (0.012, 0.15)
    limit = 1.2 if out > 0.03 and not loose else 0.5  # clear of the panel the arm may take a bigger step to another shape
    found = []
    for seed in (planned(out, phi), now["q"]):
      q, e, r = solve(out, phi, seed)
      found.append((bool(e < pos and r < rot and np.abs(q - now["q"]).max() < limit), q, e, r, float(np.abs(q - now["q"]).max())))
    ahead, here = found
    # the planned shape, unless the one next to the present shape is clearly closer (else the command flips between two)
    ok, q, e, r, jump = ahead if ahead[0] and (not here[0] or ahead[4] <= here[4] + 0.1) else here
    dq = q - now["q"]
    now.update(e=e, r=r, ok=ok)
    if not ok:
      rejected.append((ep.t, out, phi, e, r, jump))
      return None
    big = float(np.abs(dq).max())
    now.update(step=dq * min(1.0, 0.08 / max(big, 1e-9)) / 5, left=5)  # per 0.1 s; all joints together, on the line
    return big <= 0.08

  def follow(out, phi, seconds, phase, contact=False, push=False):
    """Take the bar finger to ``out`` from the plate, ``phi`` m along its stroke, recomputing the arm ten times a second from where
    the switch is now (odometry), so that it stays on its path while the body sways. ``push``: the lever resists, and
    the integrator adds the force the soft arm lacks. False: it could not get there."""
    nonlocal integ, ff
    out0, phi0 = now["out"], now["phi"]
    n = max(int(seconds / ep.dt), 1)
    done, stall, i = 0.0, 0, 0
    while i < 3 * n and not ep.down:
      if i % 5 == 0:
        for part in (1.0, 0.25):  # a smaller step when the full one is refused
          k = min(done + part * 5 / (0.85 * n), 1.0)
          arrived = servo(out0 + (out - out0) * k, phi0 + (phi - phi0) * k, loose=contact)
          if arrived is not None:
            done, stall = (k if arrived else done), 0
            break
        else:
          stall += 1
        ff = ik.sag(A.level_from(ep.robot.gravity()), ep.robot.waist(), now["q"])
      if push:
        integ = np.clip(integ + 2.0 * ep.dt * (now["q"] - measured_q()), -K.PUSH_INTEG, K.PUSH_INTEG)
      elif not contact:  # against something the integrator would wind up and make the hand jump
        integ = np.clip(integ + 1.0 * ep.dt * (now["q"] - measured_q()), -0.2, 0.2)
      tick(phase)
      i += 1
      if (done >= 1.0 and i >= n) or stall >= 10:
        break
    now.update(out=out0 + (out - out0) * done, phi=phi0 + (phi - phi0) * done)
    return done >= 1.0

  seen_n = {"plate": 0, "sleeves": 0}
  far = None
  if not hasattr(ep, "self_view"):
    ep.self_view = K.SelfView(S.W, S.H)

  def encoders():  # every joint as its encoder reads it
    d = ep.ent.data
    q = (d.joint_pos[0] + d.encoder_bias[0]).cpu().numpy() + ep.rng.uniform(-0.005, 0.005, len(names))
    return dict(zip(names, q))

  def look(phase, pictures=3):
    for _ in range(pictures):
      picture(phase)

  def picture(phase):
    """One picture with the switch and the hand in it: move the remembered switch to where it is seen, and take what
    the finger sleeves show beyond the encoders as the arm's error. Seen together, mounting and calibration errors of
    the camera cancel. The pictures are averaged."""
    nonlocal corr, far
    rgb, depth, wq, g = ep.look()
    level = A.level_from(g)
    o = A.to_level(np.zeros(3), wq, g)
    Rc = np.column_stack([A.to_level(e, wq, g) - o for e in np.eye(3)])  # camera -> level
    recall()
    then = mark.p.copy()
    feet_then, n_then = feet.now(), normal(mark)
    plate = K.locate_plate(rgb, depth, INTR, Rc.T @ (mark.p - o), Rc.T @ normal(mark))
    pred = [A.to_level(c, wq, g) for c in ep.self_view.sleeves(encoders(), INTR)]
    off = []
    for c in K.find_sleeves(rgb, depth, INTR):
      d = A.to_level(c, wq, g) - np.array(pred) if pred else np.zeros((0, 3))
      i = int(np.argmin(np.linalg.norm(d, axis=1))) if len(d) else None
      if i is not None and np.linalg.norm(d[i]) < 0.07:
        off.append(d[i])
    for i in range(int(A.LATENCY / ep.dt)):  # the picture is being processed; the arm holds
      if i % 5 == 0:
        servo(now["out"], now["phi"])
      tick(phase)
    ep.sync()  # scoring only: errors of the two sightings (right/left, ahead, up in the pelvis-heading frame)
    def off_by(seen_level, true_world):
      return np.round(100 * (seen_level - ep.truth_rel(true_world)), 1).tolist()
    sighting = {"plate": None if plate is None else off_by(Rc @ plate[0] + o, p_sw), "sleeve": []}
    for c in K.find_sleeves(rgb, depth, INTR):
      p_c = A.to_level(c, wq, g)
      true = [ep.world.d.geom(f"robot/sleeve_{link}").xpos for link, _, _ in K.SLEEVES]
      errs = [p_c - ep.truth_rel(t) for t in true]
      sighting["sleeve"].append(np.round(100 * min(errs, key=np.linalg.norm), 1).tolist())
    info.setdefault("sightings", []).append(sighting)
    used = False
    if plate is not None:
      seen = Rc @ plate[0] + o
      # far from the memory: a wrong detection, or the memory is wrong. Two pictures in a row that agree: the memory.
      again = far is not None and np.linalg.norm(seen - far) < 0.03
      far = None if np.linalg.norm(seen - then) < 0.06 else seen
      if far is None or again:
        used = True
        seen_n["plate"] += 1
        # the standing body drifts and turns all the time, so old pictures age quickly: a new one counts for half or more
        gain = 1.0 if again else max(1.0 / (seen_n["plate"] + 1), 0.6)  # +1: the sighting with the hand out of the way
        n_seen = Rc @ plate[1]
        n_new = n_then + gain * (n_seen / np.linalg.norm(n_seen) - n_then)
        feet.take(then + gain * (seen - then), n_new / np.linalg.norm(n_new), feet_then, level)
        recall()
        mark.height = float(mark.p[2])
    if off:
      seen_n["sleeves"] += 1
      gain = max(1.0 / seen_n["sleeves"], 0.25)
      corr = np.clip(corr + gain * (-np.mean(off, axis=0) - corr), -0.09, 0.09)
    info.setdefault("looks", []).append({
      "phase": phase, "plate": used, "sleeves": len(off),
      "switch_err_cm": round(100 * float(np.linalg.norm(mark.p - ep.truth_rel(p_sw))), 1),  # scoring only
      "relative": relative_error()})

  def sideways(out):
    """How far the robot believes its pinch point is off the switch axis (m)."""
    g = ep.robot.gravity()
    pinch = ik.points(A.level_from(g), ep.robot.waist(), measured_q(), K.PINCH)[0]
    err = hand_pose(out, now["phi"])[0] - (pinch - corr)
    n = normal(mark)
    return float(np.linalg.norm(err - (err @ n) * n))

  def read(view):
    """Take in a camera result taken with the hand out of the way; returns the lever angle or None."""
    if view is None:
      return None
    turn_to(mark, view[3])
    if view[2] >= 0.85 * info.get("plate_px", 0):  # enough of the plate to trust its middle
      mark.p = view[0]
      info["plate_px"] = max(info.get("plate_px", 0), view[2])
    return view[1]

  def look_at_switch(gate=0.12):
    def taken():
      view = see_switch(ep, mark, gate)
      recall()
      angle = read(view)
      anchor()
      return angle

    ep.settle(waist_to, hold=0.5)
    angle = taken()
    if angle is None:  # look straight at it
      ep.settle(ep.aim(mark), hold=0.5)
      angle = taken()
      ep.settle(waist_to, hold=0.3)
    return angle

  def verdict():
    """Set, not set or uncertain: two views, and each reading must be near one of the switch's two positions."""
    readings, sides = [], []
    for waist in (waist_to, (waist_to[0] + 0.2, 0.0, waist_to[2] - 0.05)):
      ep.settle(waist, hold=0.5)
      recall()
      view = see_switch(ep, mark, 0.1)
      angle = None if view is None else view[1]
      readings.append(None if angle is None else round(angle, 1))
      if angle is not None and min(abs(angle - a) for a in K.POSITIONS) < 12:
        sides.append(min(K.POSITIONS, key=lambda a: abs(angle - a)))
    info["read_after"] = readings
    if len(sides) == 2 and sides[0] == sides[1]:
      return "set" if abs(sides[0] - goal) < 1 else "not set"
    return "uncertain"

  def done():
    if rows:
      keys = ("phase", "t", "out", "phi", "ik_err", "ik_rot", "accepted", "q_cmd", "q_meas", "finger_cmd",
              "finger_meas", "mark", "corr", "pitch", "true_hand", "lever", "pelvis", "integ", "ff", "true_mark",
              "quat", "qpos", "psi", "feet_yaw")
      record.parent.mkdir(parents=True, exist_ok=True)
      q_sw = np.zeros(4)
      mujoco.mju_mat2Quat(q_sw, R_sw.flatten())
      np.savez_compressed(record, rejected=np.array(rejected), switch_quat=q_sw,
                          **{k: np.array(v) for k, v in zip(keys, zip(*rows))})
    info["refused_steps"] = len(rejected)
    return info

  upper.hand_command[0, finger] = torch.tensor(K.PUSH_HAND, dtype=torch.float32, device=ep.env.device)
  ep.note = "switch: looking"
  angle = look_at_switch()
  info["seen"] = angle is not None
  info["read_before"] = None if angle is None else round(angle, 1)
  info["true_before"] = round(ep.angle(), 1)  # scoring only
  if angle is None:
    info["reason"] = "lever not read"
    return done()
  if abs(angle - goal) < 15:
    info.update(reason="already set", confirmed=True, verdict="set")
    return done()
  way = math.copysign(1.0, goal - angle)  # +1: the lever is to turn anticlockwise

  def plan():
    """(first posture, stroke start, stroke end, slope, lean, the arm shapes on the way, waist) with the switch where it
    now seems to be. Several ways of laying the bar, waist angles and arm shapes are tried; the way in and the stroke
    must be reachable without a jump."""
    best = (None, 0.0, -math.inf, 0.0, 0.6, None, waist_to)
    level, measured = A.level_from(ep.robot.gravity()), ep.robot.waist()
    for gamma, lean in ((g, b) for g in K.BAR_SLOPES for b in K.BAR_LEANS):
      start = K.push_start(angle, way, gamma)
      for dy, dp in ((0.0, 0.0), (0.0, 0.1), (-0.1, 0.0), (0.1, 0.0), (0.0, -0.1), (-0.1, 0.15)):
        waist = measured + np.array((dy, 0.0, dp))  # as the encoders would read it there

        def pose(out, phi, q0):
          target, R_des = hand_pose(out, phi, (gamma, lean))
          return ik.pose(level, waist, target + corr, R_des, q0)

        for seed in [None, *ik.seeds]:
          q_start, e, r = pose(K.PUSH_OUT, start, seed)
          if e >= 0.012 or r >= 0.15:
            continue
          q, ok, way_in = q_start, True, [q_start]
          for out in np.linspace(K.PUSH_OUT, K.PRE_OUT, 7)[1:]:  # backwards, out to the start
            q_next, e, r = pose(out, start, q)
            if e >= 0.012 or r >= 0.15 or np.abs(q_next - q).max() > 0.5:
              ok = False
              break
            q = q_next
            way_in.append(q)
          if not ok:
            continue
          q_pre, q, sweep, phis = q, q_start, [q_start], [start]
          while phis[-1] < K.PUSH_TO - 1e-6:
            phi = min(phis[-1] + 0.01, K.PUSH_TO)
            q_next, e, r = pose(K.PUSH_OUT, phi, q)
            if e > 0.012 or r > 0.15 or np.abs(q_next - q).max() > 0.5:
              break
            q = q_next
            sweep.append(q)
            phis.append(phi)
          if phis[-1] > best[2] + 1e-6:
            waist_new = (waist_to[0] + dy, waist_to[1], waist_to[2] + dp)
            best = (q_pre, start, phis[-1], gamma, lean, (np.array(way_in), np.array(sweep), np.array(phis)), waist_new)
          if phis[-1] >= K.PUSH_TO - 1e-6:
            return best
    return best

  q_side = rest.copy()
  q_side[0], q_side[1], q_side[3] = -0.35, -0.75, -0.1
  move(q_side, 1.0, "to side")
  look_at_switch(0.10)  # the arm has moved the robot: look again with the hand out of the way
  q_pre, start, phi_end, gamma, lean, path, waist_to = plan()
  now.update(path=path, gamma=gamma, lean=lean, plan_yaw=feet.now()[1])
  info["stroke_cm"] = None if q_pre is None else round(100 * (phi_end - start))
  info["bar_deg"] = [round(math.degrees(gamma)), round(math.degrees(lean))]
  if phi_end < K.PUSH_MIN:
    info["reason"] = "out of reach"
    move(rest, 1.0, "back", comp=False)
    return done()
  move(q_pre, 1.6, "to start")
  now.update(out=K.PRE_OUT, phi=start)

  def believed_miss():
    """(out, in the plate's plane) by which the robot thinks the pinch point misses its target (cm)."""
    pinch = ik.points(A.level_from(ep.robot.gravity()), ep.robot.waist(), measured_q(), K.PINCH)[0]
    err = hand_pose(now["out"], now["phi"])[0] - (pinch - corr)
    n = normal(mark)
    return [round(-100 * float(err @ n), 1), round(100 * float(np.linalg.norm(err - (err @ n) * n)), 1)]

  def true_tip():  # scoring only: the bar finger's tip from the true switch (right, up, out), and the lever's angle
    ep.sync()
    b = ep.world.m.body("robot/right_wrist_yaw_link").id
    v = ep.world.d.xpos[b] + ep.world.d.xmat[b].reshape(3, 3) @ K.BAR_TIP - p_sw
    return {"tip_cm": np.round(100 * np.array((-v @ R_sw[:, 1], v @ R_sw[:, 2], -v @ R_sw[:, 0])), 1).tolist(),
            "lever": round(ep.angle())}

  ep.note = "switch: approaching"
  reached = True
  for out in (K.PRE_OUT, 0.05, 0.035, 0.022):
    reached = follow(out, start, 1.0, "approach")
    if not reached:
      info["reason"] = "lost the path on the way in"
      break
    for _ in range(3):
      follow(out, start, 0.4, "hold")
      look(f"look {100 * out:.1f}")
      follow(out, start, 0.6, "correct")
      off = sideways(out)
      if off < 0.012:
        break
    info.setdefault("sideways_cm", []).append(round(100 * off, 1))
    if out <= 0.035 and off > 0.02:
      reached = False
      info["reason"] = "not lined up"
      break
  if reached:
    reached = follow(K.PUSH_OUT, start, 1.0, "in", contact=True)
    if not reached:
      info["reason"] = "lost the path on the way in"

  if reached:
    look("look in", pictures=2)  # the switch as it is just before the stroke
    info["at_start"] = true_tip() | {"relative": relative_error(), "believed": believed_miss(), "corr": np.round(100 * corr, 1).tolist()}
    ep.note = "switch: turning"
    integ[:] = np.clip(integ, -0.2, 0.2)
    info["swept"] = follow(K.PUSH_OUT, phi_end, K.PUSH_SECONDS, "turn", contact=True, push=True)
    info["at_end"] = true_tip() | {"relative": relative_error(), "believed": believed_miss()}
    for _ in range(int(0.4 / ep.dt)):
      tick("hold")
    info["true_after_turn"] = round(ep.angle(), 1)  # scoring only

  ep.note = "switch: withdrawing"
  follow(K.PRE_OUT, now["phi"], 1.2, "out", contact=True)  # straight out, without sweeping back
  integ[:] = 0.0
  move(q_side, 1.0, "to side")
  ep.note = "switch: checking"
  info["verdict"] = verdict()
  info["confirmed"] = info["verdict"] == "set"
  ep.note = f"switch: {info['verdict']}"
  integ[:] = 0.0
  move(rest, 1.0, "back", comp=False)
  for _ in range(int(0.8 / ep.dt)):
    ep.step(waist=ep.aim(mark))
  return done()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True)
  ap.add_argument("--checkpoint", default=None)
  ap.add_argument("--stand", required=True, help="run directory of the standing controller")
  ap.add_argument("--stand-checkpoint", default=None)
  ap.add_argument("--episodes", type=int, default=6)
  ap.add_argument("--seed", type=int, default=63000)
  ap.add_argument("--video", type=int, default=0, help="record the first N episodes")
  ap.add_argument("--video-dir", default="output/video/selector_switch")
  ap.add_argument("--name", default="knob_round")
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--aligned", action="store_true", help="start standing at the switch (no gauge, no walk to it)")
  ap.add_argument("--attempts", type=int, default=2)
  a = ap.parse_args()
  torch.set_num_threads(2)
  def newest(run, name):
    run = Path(run)
    ckpt = Path(name) if name else max(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    return ckpt if ckpt.exists() else run / ckpt

  ckpt, stand_ckpt = newest(a.run, a.checkpoint), newest(a.stand, a.stand_checkpoint)

  cfg = A.make_walk_cfg()
  cfg.scene.num_envs = 1
  cfg.scene.entities["panel"] = EntityCfg(spec_fn=K.physics_spec)
  cfg.terminations.pop("time_out")
  cfg.terminations.pop("fell_over")
  cfg.events.pop("push_robot")
  twist = cfg.commands["twist"]
  twist.heading_command, twist.rel_standing_envs, twist.rel_heading_envs, twist.rel_forward_envs = False, 0.0, 0.0, 0.0
  twist.resampling_time_range = (1e9, 1e9)
  twist.debug_vis = False
  twist.ranges.heading = None
  cfg.seed = a.seed
  robot = cfg.scene.entities["robot"]  # right-hand motor gains for the switch: a per-command setting on the real Dex3
  cfg.scene.entities["robot"] = replace(robot, articulation=replace(robot.articulation, actuators=tuple(
    replace(c, stiffness=K.FINGER_KP, damping=K.FINGER_KD) if any("_hand_" in n for n in c.target_names_expr) else c
    for c in robot.articulation.actuators)))
  env = ManagerBasedRlEnv(cfg, device=a.device)
  venv = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(venv, asdict(load_rl_cfg("G1-Dex3-Walk")), device=a.device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=a.device)
  walk = runner.get_inference_policy(device=a.device)
  runner = MjlabOnPolicyRunner(venv, asdict(load_rl_cfg("G1-Dex3-Stand")), device=a.device)
  runner.load(str(stand_ckpt), load_cfg={"actor": True}, strict=True, map_location=a.device)
  stand = runner.get_inference_policy(device=a.device)
  lever_dof = int(env.sim.mj_model.joint("panel/turn").dofadr[0])

  out = ROOT / "output/inspect/knob"
  (out / "traj" / a.name).mkdir(parents=True, exist_ok=True)
  mujoco.mj_saveModel(env.sim.mj_model, str(out / "traj" / a.name / "physics.mjb"))  # for offline contact checks
  res, video = [], []
  guard = torch.inference_mode()
  guard.__enter__()
  for i in range(a.episodes):
    seed = a.seed + i
    sc, xy, yaw = A.make_scene(seed, press=True)
    world = KnobWorld(sc, out / "tmp" / a.name)
    env.reset(seed=seed)
    ent, panel = env.scene["robot"], env.scene["panel"]
    p_sw, R_sw = PR.button_frame(sc, world.button)
    if a.aligned:  # world side: stand the robot in front of the switch, give or take
      f = -R_sw[:2, 0] / np.linalg.norm(R_sw[:2, 0])
      r = np.random.default_rng(seed + 61)
      xy = p_sw[:2] + f * PR.STAND + np.array([-f[1], f[0]]) * PR.LATERAL + r.uniform(-0.025, 0.025, 2)
      yaw = math.atan2(-f[1], -f[0]) + float(r.uniform(-0.07, 0.07))
    pose = ent.data.default_root_state[0:1, :7].clone()
    pose[0, :2] = torch.tensor(xy, dtype=torch.float32, device=env.device) + env.scene.env_origins[0, :2]
    pose[0, 3:7] = torch.tensor([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)], dtype=torch.float32, device=env.device)
    ent.write_root_link_pose_to_sim(pose)
    ent.write_root_link_velocity_to_sim(torch.zeros(1, 6, device=env.device))
    q_sw = np.zeros(4)
    mujoco.mju_mat2Quat(q_sw, R_sw.flatten())
    mocap = torch.tensor([[*p_sw, *q_sw]], dtype=torch.float32, device=env.device)
    mocap[0, :3] += env.scene.env_origins[0]
    panel.write_mocap_pose_to_sim(mocap)
    initial = float(K.POSITIONS[seed % 2])  # both directions equally often
    goal = -initial  # the operator asks for the other position
    panel.write_joint_position_to_sim(torch.tensor([[math.radians(initial)]], dtype=torch.float32, device=env.device))
    env.sim.forward()
    ep = KnobEpisode(env, venv, walk, stand, world, seed, i < a.video)
    ep.lever_dof = lever_dof
    ep.sync()
    for side in (0, 7):
      ep.upper.arm_command[0, side + 3] = 1.45
    for _ in range(int(1.0 / ep.dt)):
      ep.step(waist=(0.0, 0.0, 0.0))
    vmin, vmax, start, sweep = sc["spec"]
    spec = G.GaugeSpec(vmin, vmax, start, sweep)
    ep.standing = True  # stand still and measure the gyro's bias, as a real robot does at start-up
    for _ in range(int(3.0 / ep.dt)):  # the arms arrive, the body settles
      ep.step(waist=(0.0, 0.0, 0.0))
    feet, readings, heading = Feet(ep, None), [], []
    for _ in range(int(5.0 / ep.dt)):
      ep.step(waist=(0.0, 0.0, 0.0))
      readings.append(ep.robot.gyro())
      q = ep.legs_seen[-1]
      heading.append(np.mean([math.atan2(R[0, 1], R[0, 0]) for R, _ in feet._feet(q)]))  # pelvis seen from the feet
    ep.standing = False
    bias_est, raw_gyro = np.mean(readings, axis=0), ep.robot.gyro
    # what the pelvis really turned over its planted feet meanwhile (leg encoders) is motion, not bias
    bias_est = bias_est - np.array((0.0, 0.0, np.polyfit(np.arange(len(heading)) * ep.dt, np.unwrap(heading), 1)[0]))
    ep.robot.gyro = lambda raw=raw_gyro, b=bias_est: raw() - b
    rec = {"seed": seed, "initial": initial, "goal": goal, "height": sc["height"], "found": False, "value": None,
           "err": None}
    ep.button_world = p_sw
    target = None if a.aligned else ep.search()
    rec["found"] = target is not None
    if target is not None:
      ep.marks.append(target)
      ep.approach(target)
      ep.sync()
      if sc["glare"]:
        world.lamp_from_here()
      if not ep.down:
        value, _, _ = ep.read(target, spec)
        if value is not None:
          rec["value"], rec["err"] = value, (value - sc["value"]) / (vmax - vmin)
    mark = None
    if a.aligned:  # robot side from here: find the switch in the picture
      ep.standing = True
      ep.settle((-0.25, 0.0, -0.35), hold=0.6)
      rgb, depth, wq, g = ep.look()
      found = K.find_switch(rgb, depth, INTR)
      if found:
        c, n_opt, _ = max(found, key=lambda x: len(x[2]))
        n3 = normal_of(n_opt, wq, g)
        mark = A.Target(A.to_level(c, wq, g), n3[:2] / np.linalg.norm(n3[:2]), 1.0)
        turn_to(mark, n3, 1.0)
    elif target is not None and not ep.down:
      given = np.asarray(world.button) + np.random.default_rng(seed + 47).uniform(-0.02, 0.02, 2)  # operator's figure
      rel, seen = switch_rel(ep, target, given)
      ep.note = "walking to the switch"
      ep.approach(target, rel=rel, stand=PR.STAND, lateral=PR.LATERAL, tol=0.06, limit=40.0)
      rec["switch_seen_from_afar"] = bool(seen)
      right = np.array([-target.face[1], target.face[0]])
      mark = A.Target(target.p + np.array([*(right * rel[0] + target.face * rel[2]), rel[1]]), target.face, 1.0)
    if mark is not None:
      ep.marks.append(mark)
      mark.height = float(mark.p[2])
      rec["turns"] = []
      for attempt in range(a.attempts):  # if the camera does not say it is set: walk up again and once more
        if ep.down:
          break
        ep.standing = False
        rec["close_in"] = square_up(ep, mark)
        ep.standing = True
        for _ in range(int(1.5 / ep.dt)):
          ep.step(waist=WAIST)
        rec["turns"].append(turn_switch(ep, mark, goal, out / "traj" / a.name / f"{seed}_{attempt}.npz"))
        if rec["turns"][-1].get("confirmed"):
          break
    rec["true_end"] = round(ep.angle(), 1)
    rec["turned"] = bool(abs(rec["true_end"] - goal) < 8)
    rec["confirmed"] = bool(rec.get("turns") and rec["turns"][-1].get("confirmed"))
    rec.update(fell=ep.fell, stopped_on_tilt=ep.down, time_s=round(ep.t, 1))
    rec["gyro_bias_left"] = round(float(np.abs(ep.robot.gyro_bias - bias_est).max()), 4)  # scoring only
    res.append(rec)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    if ep.frames:
      video += ep.frames + [ep.frames[-1]] * 15
    (out / f"{a.name}.json").write_text(json.dumps({"checkpoint": str(ckpt), "stand": str(stand_ckpt), "episodes": res}, indent=1))

  n = len(res)
  conf = [r["confirmed"] for r in res]
  false = sum(c and not r["turned"] for c, r in zip(conf, res))
  summary = (f"{n} rounds: gauge found {sum(r['found'] for r in res)}, read {sum(r['value'] is not None for r in res)},"
             f" switch turned {sum(r['turned'] for r in res)}, confirmed by camera {sum(conf)},"
             f" false confirmations {false},"
             f" fell {sum(r['fell'] for r in res)}, median time {np.median([r['time_s'] for r in res]):.0f} s")
  print(summary)
  (out / f"{a.name}.json").write_text(json.dumps({"checkpoint": str(ckpt), "stand": str(stand_ckpt), "summary": summary, "episodes": res}, indent=1))
  if video:
    import imageio

    path = ROOT / a.video_dir / f"{a.name}_mujoco.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, video, fps=20, macro_block_size=1)
    print("video", path)


if __name__ == "__main__":
  main()
