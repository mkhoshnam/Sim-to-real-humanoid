"""Goal C, second step: turn a selector switch (lever handle on a yellow plate) to the position the operator asks for.

The index finger of the right hand, held straight like a bar towards the switch axis, is moved straight across the
right-hand end of the lever until the lever is past the middle; the switch then snaps into the other position. The wrist
does not turn. (Pinching the lever and twisting the wrist, and pushing with the thumb tip, were tried first and failed.)

Robot side: the switch is found by colour and depth, its angle is read from the lever, and the hand is guided by the
camera: it sees the switch and blue sleeves on the three finger tips (tape on the real hand) and corrects the gap between
them, so mounting error, arm sag and odometry error cancel. Success is read back by the camera.
World side: plate, hinge with two snap-in positions (physics), and how they look.

Angles: degrees from horizontal, positive = right end of the lever up as the robot sees it.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
from scipy import ndimage

import press as PR
from g1pp import gauge3 as G
from g1pp import robot as R

POSITIONS = (-45.0, 45.0)  # deg: the two snap-in positions
LENGTH, WIDTH, PROUD = 0.065, 0.014, 0.030  # m: lever
PLATE_R = 0.045
DETENT, FRICTION = 0.25, 0.08  # Nm: snap torque between the positions, dry friction
# The hand as a gripper (finger angles found by a search over the Dex3 geometry): the jaws point JAW_DIR away from the
# hand's own axis, towards the thumb side; both jaws reach equally far and close about the same centre.
HAND_JOINTS = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
OPEN = (0.0, -0.15, -0.28, 0.0, 1.56, 0.0, 1.56)  # jaws 7.4 cm apart
# Finger motor gains while working the switch (the Dex3 motor command carries kp and kd per joint). The default 2 Nm/rad
# gives way under the lever's detent; the torque limit of the motors stays 1.4 Nm (thumb_0 2.45).
FINGER_KP, FINGER_KD = 8.0, 0.3
JAW_DIR = math.radians(50.0)
U = np.array((math.cos(JAW_DIR), math.sin(JAW_DIR), 0.0))  # towards the tips (wrist frame)
S = np.array((-math.sin(JAW_DIR), math.cos(JAW_DIR), 0.0))  # from the finger jaw to the thumb
PINCH = 0.135 * U - 0.053 * S  # the point between the jaws, 1.1 cm behind the tips (wrist frame)
# The lever is pushed round with the index finger held straight, lying like a bar towards the switch axis and moved
# straight across the right-hand end of the lever. The end meets the bar at its full radius wherever it is along the bar,
# so a centimetre or two of error along the lever does not matter. (Pinching the lever and twisting the wrist was tried
# first: the finger tips only reach the outer part of a lever 3 cm proud of the panel. Pushing with the thumb tip came
# next: it had to meet a narrow band of radius, and the soft arm gave way sideways, past the end of the lever.)
PUSH_HAND = (0.0, 0.0, -1.5, 0.0, 0.0, 1.57, 1.74)  # index straight, thumb and middle finger folded away
BAR_TIP = np.array((0.213, -0.005, 0.028))  # m: tip of the straight index finger (wrist frame); it points along wrist x
PUSH_TIP_R = 0.010  # m: the tip stops this far short of the switch axis, so it does not meet the other end of the lever
PUSH_OUT = 0.009  # m: finger tip centre, out from the switch plate; the finger leans away from the panel behind it
PRE_OUT = 0.075  # m: and where the straight approach starts
PUSH_BEHIND = 0.042  # m: the bar starts this far short of the lever end (half thickness of the finger + margin)
PUSH_TO = 0.045  # m: commanded end of the stroke, past the switch axis; the soft arm falls short of it
PUSH_MIN = 0.030  # m: the least stroke end that is worth trying
BAR_SLOPES, BAR_LEANS = (0.0, -0.4, 0.4), (0.6, 0.35)  # rad: the ways of laying the bar that are tried, in this order
STAND, LATERAL = 0.31, 0.02  # m: the switch ahead of the pelvis and to its left; where the bench can reach the stroke
PUSH_INTEG = 0.25  # rad: how much the integrator may add to the arm command while pushing (the arm is soft)
PUSH_SECONDS = 1.8  # s: a brisk stroke; the standing body gives way under the load, more the longer it lasts
# blue sleeves on the three finger tips: link, centre in the link, capsule axis
SLEEVES = (("right_hand_index_1_link", (0.040, -0.002, 0.0), (0.7071068, 0.0, 0.7071068, 0.0)),
           ("right_hand_middle_1_link", (0.040, -0.002, 0.0), (0.7071068, 0.0, 0.7071068, 0.0)),
           ("right_hand_thumb_2_link", (-0.002, 0.040, 0.0), (0.7071068, -0.7071068, 0.0, 0.0)))
SLEEVE_R = 0.0137
KP = np.array((60.0, 60.0, 60.0, 60.0, 40.0, 20.0, 20.0))  # arm joint stiffness of the controller (Nm/rad)


# ------------------------------------------------------------------------------------------------ world


def lever_quat(angle_deg: float) -> np.ndarray:
  """Rotation of the lever in the switch frame (x into the panel, y the robot's left, z up)."""
  h = -math.radians(angle_deg) / 2
  return np.array([math.cos(h), math.sin(h), 0.0, 0.0])


# Contact of the switch parts. MuJoCo's default is soft in proportion to the masses that meet: a finger pushed with 10 N
# sank 1 cm into the light lever and came out on its other side. A real lever is solid.
SOLID = {"solref": (0.01, 1.0), "solimp": (0.99, 0.999, 0.001, 0.5, 2.0)}  # solref time: twice the walking time step


def physics_spec() -> mujoco.MjSpec:
  """Panel plate + lever on a hinge. The entity's origin is the switch plate surface, +x points into the panel."""
  spec = mujoco.MjSpec()
  spec.compiler.degree = False  # the hinge range below is in radians
  base = spec.worldbody.add_body(name="panel")
  base.add_geom(name="plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.01, 0.5, 0.4), pos=(0.01, 0.0, 0.0),  # surface at x = 0
                priority=2, friction=(0.3, 0.005, 0.0001), **SOLID)  # painted steel against a plastic finger tip
  lever = base.add_body(name="lever")
  lim = math.radians(POSITIONS[1] + 7)
  lever.add_joint(name="turn", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(-1.0, 0.0, 0.0), range=(-lim, lim),
                  limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=0.03, frictionloss=FRICTION, armature=0.001)
  lever.add_geom(name="lever", type=mujoco.mjtGeom.mjGEOM_BOX, size=(PROUD / 2 - 0.001, LENGTH / 2, WIDTH / 2),
                 pos=(-PROUD / 2 - 0.001, 0.0, 0.0), mass=0.08,  # 2 mm clear of the panel
                 priority=2, friction=(1.0, 0.005, 0.0001), **SOLID)
  return spec


def detent_torque(angle_rad: float) -> float:
  """Snap-in torque: pushes away from the middle, holds at the two positions."""
  return DETENT * math.sin(math.pi * angle_rad / math.radians(POSITIONS[1]))


def add_visuals(spec: mujoco.MjSpec, sc: dict, offset) -> None:
  p, Rm = PR.button_frame(sc, offset)
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, Rm.flatten())
  turn = (0.7071068, 0.0, 0.7071068, 0.0)
  plate_q = np.zeros(4)
  mujoco.mju_mulQuat(plate_q, q, np.array(turn))
  spec.worldbody.add_geom(name="switch_plate", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(PLATE_R, 0.006, 0.0),
                          pos=p + 0.006 * Rm[:, 0], quat=plate_q, rgba=(0.92, 0.72, 0.04, 1.0))
  body = spec.worldbody.add_body(name="lever_vis", mocap=True, pos=p, quat=q)
  body.add_geom(name="lever_vis", type=mujoco.mjtGeom.mjGEOM_BOX, size=(PROUD / 2, LENGTH / 2, WIDTH / 2),
                pos=(-PROUD / 2, 0.0, 0.0), rgba=(0.04, 0.04, 0.045, 1.0))


def add_sleeves(robot: mujoco.MjSpec) -> None:
  """Blue sleeves on the finger tips (strips of tape on the real hand). Camera model only."""
  for link, pos, quat in SLEEVES:
    robot.body(link).add_geom(name=f"sleeve_{link}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=(SLEEVE_R, 0.0035, 0.0),
                              pos=pos, quat=quat, rgba=(0.02, 0.12, 0.85, 1.0), contype=0, conaffinity=0, group=2)


# ------------------------------------------------------------------------------------------------ robot: seeing


def _points(yx, depth, intr):
  fx, fy, cx, cy = intr
  z = depth[yx[:, 0], yx[:, 1]]
  ok = (z > 0.15) & (z < 4.0)
  z, yx = z[ok], yx[ok]
  return np.stack(((yx[:, 1] + 0.5 - cx) / fx * z, (yx[:, 0] + 0.5 - cy) / fy * z, z), 1), yx


def yellow(rgb):
  r, g, b = (rgb[..., k].astype(np.int32) for k in range(3))
  return (r > 60) & (20 * g > 11 * r) & (10 * g < 10 * r) & (2 * b < g)


def find_switch(rgb, depth, intr):
  """Yellow round plates of switch size. [(centre_opt, normal_opt, pixel mask incl. lever)]"""
  fx = intr[0]
  mask = ndimage.binary_opening(yellow(rgb))
  lab, _ = ndimage.label(ndimage.binary_closing(mask, iterations=3))
  out = []
  for i, sl in enumerate(ndimage.find_objects(lab), start=1):
    blob = (lab[sl] == i) & mask[sl]
    if blob.sum() < 150:
      continue
    full = ndimage.binary_fill_holes(lab[sl] == i)
    yx = np.argwhere(blob) + [sl[0].start, sl[1].start]
    height, width = depth.shape
    if yx[:, 0].min() < 2 or yx[:, 1].min() < 2 or yx[:, 0].max() > height - 3 or yx[:, 1].max() > width - 3:
      continue  # cut off by the image border: its middle would be wrong
    pts, _ = _points(yx, depth, intr)
    if len(pts) < 100:
      continue
    n, _ = G._plane(pts, iters=8, floor=0.002)  # the face, without the plate's rim
    n = n if n @ pts.mean(0) < 0 else -n  # towards the camera
    d_ = pts @ n
    face = pts[np.abs(d_ - np.percentile(d_, 80)) < 0.003]
    c = np.median(face if len(face) > 60 else pts, 0)
    major = 2 * math.sqrt(max(np.linalg.eigvalsh(np.cov(yx.T))[1], 0)) * c[2] / fx
    if not 0.025 < major < 0.06:
      continue
    # centre from the outline (the lever hides part of the plate): middle of the filled region, on the plate plane
    fyx = np.argwhere(full) + [sl[0].start, sl[1].start]
    mid = 0.5 * (fyx.min(0) + fyx.max(0))
    ray = np.array([(mid[1] + 0.5 - intr[2]) / fx, (mid[0] + 0.5 - intr[3]) / intr[1], 1.0])
    centre = ray * float(c @ n) / float(ray @ n)
    out.append((centre, n, fyx))
  return out


def locate_plate(rgb, depth, intr, expected, hint):
  """(centre, normal) of the plate face near ``expected``, also when a hand hides part of it, or None.

  The centre is that of a circle of the plate's known radius through the visible rim. A rim point has the panel, further
  away, next to it; where the neighbour is nearer (lever, fingers) the edge is something in front and is not used.
  All in the optical frame; ``hint``: the face normal as remembered."""
  yx = np.argwhere(yellow(rgb))
  if len(yx) < 100:
    return None
  pts, yx = _points(yx, depth, intr)
  near = np.linalg.norm(pts - expected, axis=1) < 0.08
  pts, yx = pts[near], yx[near]
  if len(pts) < 150:
    return None
  n, _ = G._plane(pts, iters=8, floor=0.002)
  n = n if n @ pts.mean(0) < 0 else -n
  if n @ hint < math.cos(math.radians(30)):  # mostly the plate's side or the lever: trust the memory
    n = hint / np.linalg.norm(hint)
  h = pts @ n  # height towards the camera
  level = np.percentile(h, 70)
  face = np.abs(h - level) < 0.003
  pts, yx = pts[face], yx[face]
  if len(pts) < 100:
    return None
  seen = np.zeros(depth.shape, bool)
  seen[yx[:, 0], yx[:, 1]] = True
  fx, fy, cx, cy = intr
  rim = np.zeros(len(yx), bool)
  for step in ((3, 0), (-3, 0), (0, 3), (0, -3)):
    nb = np.clip(yx + step, 0, np.array(depth.shape) - 1)
    z = depth[nb[:, 0], nb[:, 1]]
    q = np.stack(((nb[:, 1] + 0.5 - cx) / fx * z, (nb[:, 0] + 0.5 - cy) / fy * z, z), 1)
    rim |= ~seen[nb[:, 0], nb[:, 1]] & (z > 0.15) & (q @ n - level < -0.005)
  if rim.sum() < 40:
    return None
  u = np.cross(n, (0.0, 1.0, 0.0))
  u /= np.linalg.norm(u)
  v = np.cross(n, u)
  x = np.stack((pts[rim] @ u, pts[rim] @ v), 1)
  c = np.array([np.median(pts @ u), np.median(pts @ v)])
  for _ in range(25):
    d = x - c
    r = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    res = r - PLATE_R
    w = 1.0 / (1.0 + (res / 0.003) ** 2)
    jac = -d / r[:, None]
    c = c - np.linalg.solve((jac * w[:, None]).T @ jac + 1e-6 * np.eye(2), (jac * w[:, None]).T @ res)
  d = x - c
  good = np.abs(np.linalg.norm(d, axis=1) - PLATE_R) < 0.004
  if good.sum() < 40:
    return None
  angles = np.sort(np.arctan2(d[good, 1], d[good, 0]))
  gaps = np.diff(np.append(angles, angles[0] + 2 * math.pi))
  if 2 * math.pi - gaps.max() < math.radians(110):  # too short an arc to fix the centre
    return None
  return c[0] * u + c[1] * v + n * level, n


def lever_angle(rgb, depth, intr, centre, normal, mask_yx, up_opt):
  """Angle of the lever (deg) from the pixels that stick out of the plate, or None.

  ``centre``, ``normal`` from find_switch; ``up_opt`` gravity-up in the optical frame (IMU + waist encoders)."""
  up = up_opt - (up_opt @ normal) * normal
  up /= np.linalg.norm(up)
  right = np.cross(up, normal)  # as seen by someone facing the plate
  lo, hi = mask_yx.min(0) - 6, mask_yx.max(0) + 7
  lo = np.maximum(lo, 0)
  hi = np.minimum(hi, depth.shape)
  yy, xx = np.mgrid[lo[0]:hi[0], lo[1]:hi[1]]
  yx = np.stack((yy.ravel(), xx.ravel()), 1)
  pts, yx = _points(yx, depth, intr)
  d = pts - centre
  out, u, v = d @ normal, d @ right, d @ up
  r, g, b = (rgb[yx[:, 0], yx[:, 1], k].astype(np.int32) for k in range(3))
  blue = (b > 70) & (10 * b > 16 * r) & (10 * b > 13 * g)
  top = (out > PROUD - 0.005) & (out < PROUD + 0.012) & (np.hypot(u, v) < 0.040) & ~yellow(rgb)[yx[:, 0], yx[:, 1]] & ~blue
  if top.sum() < 80:
    return None
  w, V = np.linalg.eigh(np.cov(np.stack((u[top], v[top]))))
  if w[1] < 4 * w[0]:
    return None  # not a long thing: the lever is partly hidden
  a = math.degrees(math.atan2(V[1, 1], V[0, 1]))
  return (a + 90) % 180 - 90


def find_sleeves(rgb, depth, intr):
  """Blue finger sleeves: their centres in the optical frame."""
  r, g, b = (rgb[..., k].astype(np.int32) for k in range(3))
  mask = ndimage.binary_opening((b > 70) & (10 * b > 18 * r) & (10 * b > 14 * g))
  lab, _ = ndimage.label(mask)
  out = []
  for i, sl in enumerate(ndimage.find_objects(lab), start=1):
    yx = np.argwhere(lab[sl] == i) + [sl[0].start, sl[1].start]
    if len(yx) < 60:
      continue
    pts, _ = _points(yx, depth, intr)
    if len(pts) < 40:
      continue
    c = np.median(pts, 0)
    out.append(c + 0.7 * SLEEVE_R * c / np.linalg.norm(c))  # from the visible surface to the middle
  return out


# ------------------------------------------------------------------------------------------------ robot: arm


def grip_frame(normal, jaw_deg: float) -> np.ndarray:
  """Wanted wrist rotation in the level frame: jaws pointing into the panel, the thumb's side of the jaws at
  ``jaw_deg`` from the robot's right towards the panel's up.

  ``normal``: the direction the panel faces (towards the robot; 2 numbers for an upright panel, 3 for a tilted one)."""
  into = -np.append(np.asarray(normal, float), 0.0)[:3]
  into /= np.linalg.norm(into)
  right = np.cross(into, (0.0, 0.0, 1.0))
  right /= np.linalg.norm(right)
  up = np.cross(right, into)
  a = math.radians(jaw_deg)
  across = math.cos(a) * right + math.sin(a) * up
  return np.column_stack((into, across, np.cross(into, across))) @ np.column_stack((U, S, np.cross(U, S))).T


def _plate_axes(normal):
  n = np.append(np.asarray(normal, float), 0.0)[:3]
  n /= np.linalg.norm(n)
  right = np.cross(-n, (0.0, 0.0, 1.0))
  right /= np.linalg.norm(right)
  return n, right, np.cross(right, -n)


def push_start(theta_deg: float, way: float, gamma: float) -> float:
  """Where the stroke starts (m along the push, from the line of the bar through the switch axis), from the lever angle
  read. ``way``: +1 turns the lever anticlockwise (right end up). ``gamma``: slope of the bar (rad, outer end up)."""
  return way * LENGTH / 2 * math.sin(math.radians(theta_deg) - gamma) - PUSH_BEHIND


def push_pose(normal, way: float, gamma: float, lean: float, travel: float, out: float, offset: np.ndarray):
  """Hand pose with the bar finger ``travel`` along the push and its tip ``out`` from the plate, leaning ``lean`` rad
  away from the panel. ``offset``: finger tip from the pinch point (wrist frame). Returns (pinch point from the switch
  centre, wrist rotation), in the level frame."""
  n, right, up = _plate_axes(normal)
  along = math.cos(gamma) * right + math.sin(gamma) * up  # from the axis to the outer end of the bar
  push = way * (-math.sin(gamma) * right + math.cos(gamma) * up)
  x = -math.cos(lean) * along - math.sin(lean) * n  # the finger points at the axis and a little into the panel
  R_des = np.column_stack((x, np.cross(push, x), push))
  tip = out * n + PUSH_TIP_R * along + travel * push
  return tip - R_des @ offset, R_des


class KnobIK(PR.ArmIK):
  """Right-arm angles for a full hand pose (position of the pinch point and wrist rotation), from the robot's model."""

  def __init__(self):
    super().__init__()
    # the pressing code keeps every joint to the range the walking controller was trained with. The twisting joints hardly
    # move the body's weight, and turning a switch needs them: they get 90 % of the robot's real range.
    self.lo, self.hi = self.lo.copy(), self.hi.copy()
    for i, joint in ((2, "shoulder_yaw"), (4, "wrist_roll"), (5, "wrist_pitch"), (6, "wrist_yaw")):
      lo, hi = self.m.joint(f"right_{joint}_joint").range
      self.lo[i], self.hi[i] = max(0.9 * lo, -1.8), min(0.9 * hi, 1.8)
    self.hi[1], self.hi[3] = 0.5, 1.85  # shoulder roll and elbow also sat on the training limit when reaching in
    for name, q in zip(HAND_JOINTS, PUSH_HAND):
      self.d.qpos[self.m.joint(f"right_hand_{name}_joint").qposadr[0]] = q
    mujoco.mj_kinematics(self.m, self.d)
    R_w, p_w = self.d.xmat[self.body].reshape(3, 3), self.d.xpos[self.body]
    self.sleeves = np.array([(self.d.body(link).xpos + self.d.body(link).xmat.reshape(3, 3) @ np.array(pos) - p_w) @ R_w
                             for link, pos, _ in SLEEVES])  # sleeve centres in the wrist frame, hand open
    self.offset = BAR_TIP - PINCH  # the bar finger's tip from the pinch point
    self.seeds = [np.array(s) for s in ((-0.6, -0.3, 0.0, 0.5, 0.0, 0.0, 0.0), (-0.3, -0.6, 0.3, 0.2, 0.0, 0.0, 0.0),
                                        (-1.0, -0.2, -0.3, 0.9, 0.0, 0.0, 0.0), (-1.5, -0.2, 0.3, 1.1, 0.0, 0.0, 0.0))]
    rng = np.random.default_rng(0)
    self.seeds += [rng.uniform(self.lo, self.hi) for _ in range(6)]

  def pose(self, level_R, waist, target, Rdes, q0=None):
    """Returns (q[7], position error m, rotation error rad). target, Rdes in the level frame at the pelvis.

    With ``q0``: follow on from it with the smallest change of posture, never jumping to another arm posture."""
    m, d = self.m, self.d
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, level_R.flatten())
    best = None
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for seed in self.seeds if q0 is None else [q0]:
      q = np.clip(seed, self.lo, self.hi).copy()
      for it in range(100):
        d.qpos[:] = m.qpos0
        d.qpos[:3] = 0.0
        d.qpos[3:7] = quat
        d.qpos[self.waist] = waist
        d.qpos[self.adr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        Rw = d.xmat[self.body].reshape(3, 3)
        tip = d.xpos[self.body] + Rw @ PINCH
        ep = target - tip
        er = 0.5 * sum(np.cross(Rw[:, k], Rdes[:, k]) for k in range(3))
        if np.linalg.norm(ep) < 0.004 and np.linalg.norm(er) < 0.04:
          break
        mujoco.mj_jac(m, d, jp, jr, tip, self.body)
        J = np.vstack((jp[:, self.dof], 0.15 * jr[:, self.dof]))
        e = np.concatenate((ep, 0.15 * er))
        free = np.ones(7, bool)
        for _ in range(4):  # a joint at its limit that wants to go further is left out, the others do its share
          dq = np.zeros(7)
          Jf = J[:, free]
          pinv = Jf.T @ np.linalg.inv(Jf @ Jf.T + 2e-4 * np.eye(6))
          dq[free] = pinv @ e
          if q0 is not None:  # what the task leaves free stays close to where the arm is now (exact null space: with
            # the damped inverse the pull leaked into the task and left up to 1 cm of error)
            N = np.eye(int(free.sum())) - np.linalg.pinv(Jf, rcond=1e-3) @ Jf
            dq[free] += N @ (0.2 * (q0 - q)[free])
          stuck = free & (((q <= self.lo) & (dq < 0)) | ((q >= self.hi) & (dq > 0)))
          if not stuck.any():
            break
          free &= ~stuck
        q = np.clip(q + np.clip(dq, -0.15, 0.15), self.lo, self.hi)
      perr, rerr = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
      score = perr + 0.1 * rerr
      if best is None or score < best[0]:
        best = (score, q.copy(), perr, rerr)
      if perr < 0.006 and rerr < 0.06:
        break
    return best[1], best[2], best[3]

  def sag(self, level_R, waist, q) -> np.ndarray:
    """How far the soft arm joints give way under its own weight (rad), from the robot's own model: adding this to the
    commanded angles is ordinary gravity compensation."""
    self.tip(level_R, waist, q)
    self.d.qvel[:] = 0.0
    mujoco.mj_forward(self.m, self.d)
    return self.d.qfrc_bias[self.dof] / KP

  def points(self, level_R, waist, q, local) -> np.ndarray:
    """Points of the hand (wrist frame, one per row) in the level frame."""
    self.tip(level_R, waist, q)
    return self.d.xpos[self.body] + np.atleast_2d(local) @ self.d.xmat[self.body].reshape(3, 3).T


class SelfView:
  """What the finger sleeves should look like to the head camera, from the robot's own model and nominal camera
  calibration. A sleeve is seen from one side and partly hidden by the hand, which shifts the middle of what is visible by
  up to a centimetre; measuring this picture the same way as the real one removes that shift."""

  def __init__(self, width: int, height: int):
    spec = R.get_spec()
    add_sleeves(spec)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    self.m = spec.compile()
    self.d = mujoco.MjData(self.m)
    self.ren = mujoco.Renderer(self.m, height, width)
    self.opt = mujoco.MjvOption()
    self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    self.cam = self.m.camera("d435").id
    self.adr = lambda names: [int(self.m.joint(n).qposadr[0]) for n in names]

  def sleeves(self, joints: dict, intr) -> list:
    """Sleeve centres in the optical frame for the joint angles ``joints`` (as the encoders read them)."""
    d = self.d
    d.qpos[:] = self.m.qpos0
    for name, q in joints.items():
      d.qpos[self.m.joint(name).qposadr[0]] = q
    mujoco.mj_forward(self.m, d)
    self.ren.update_scene(d, camera=self.cam, scene_option=self.opt)
    rgb = self.ren.render().copy()
    self.ren.enable_depth_rendering()
    self.ren.update_scene(d, camera=self.cam, scene_option=self.opt)
    depth = self.ren.render().astype(np.float32).copy()
    self.ren.disable_depth_rendering()
    return find_sleeves(rgb, depth, intr)
