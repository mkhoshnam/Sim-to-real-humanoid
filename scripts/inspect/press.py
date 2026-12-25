"""Goal C, first step: press the red "acknowledge" button next to the gauge and check that its lamp turned green.

Robot side: the button is found by colour and depth in the head camera (near where the operator says it sits relative to
the gauge), the robot walks closer, computes right-arm angles with its own model from encoder and IMU readings, and
presses. Success is checked twice: by the robot (green lamp in the camera) and, for scoring only, by the button's travel.
World side: the panel plate and a sprung button (physics), and how they look.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
from scipy import ndimage

import world as W
from g1pp import gauge3 as G
from g1pp import robot as R
from g1pp.tasks.walk.env_cfg import ARM_HI_R, ARM_LO_R

TIP = np.array((0.187, -0.005, 0.028))  # right index fingertip in right_wrist_yaw_link (from the robot model)
POINT = (0.0, -0.14, -1.06, 0.0, 0.0, 1.55, 1.70)  # hand: thumb in, index straight, middle curled
ARM = tuple(f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll",
                                         "wrist_pitch", "wrist_yaw"))
TRAVEL, PRESSED = 0.012, 0.006  # m: button travel, travel that switches the lamp
CAP_R = 0.025
STAND, LATERAL = 0.40, -0.17  # m: where the button should be for pressing (ahead, left of the pelvis)


def button_layout(seed: int) -> tuple[float, float]:
  """Button position on the panel relative to the gauge (right as seen by the robot, up); known to the operator."""
  r = np.random.default_rng(seed + 31)
  return float(r.uniform(0.14, 0.20)), float(r.uniform(-0.14, -0.07))


def button_frame(sc: dict, offset) -> tuple[np.ndarray, np.ndarray]:
  """World position of the button face and the rotation (x into the panel, z up the panel)."""
  c, right, up, n = W.frame_of(sc)
  p = c + offset[0] * right + offset[1] * up + 0.012 * n
  x, z = -n, up
  return p, np.column_stack((x, np.cross(z, x), z))


# ------------------------------------------------------------------------------------------------ world


def physics_spec() -> mujoco.MjSpec:
  """Panel plate + sprung button. The entity's origin is the button face, +x points into the panel."""
  spec = mujoco.MjSpec()
  base = spec.worldbody.add_body(name="panel")
  base.add_geom(name="plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.01, 0.5, 0.4), pos=(0.042, 0.0, 0.0))
  cap = base.add_body(name="cap", pos=(0.010, 0.0, 0.0))
  cap.add_joint(name="press", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(1.0, 0.0, 0.0), range=(0.0, TRAVEL),
                limited=mujoco.mjtLimited.mjLIMITED_TRUE, stiffness=350.0, damping=6.0)
  cap.add_geom(name="cap", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(CAP_R, 0.010, 0.0),
               quat=(0.7071068, 0.0, 0.7071068, 0.0), mass=0.05)
  return spec


def add_visuals(spec: mujoco.MjSpec, sc: dict, offset) -> None:
  """Button (movable along the panel normal) and its indicator lamp in the camera model."""
  p, Rm = button_frame(sc, offset)
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, Rm.flatten())
  body = spec.worldbody.add_body(name="button_vis", mocap=True, pos=p, quat=q)
  turn = (0.7071068, 0.0, 0.7071068, 0.0)
  body.add_geom(name="button_cap", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(CAP_R, 0.010, 0.0),
                pos=(0.010, 0.0, 0.0), quat=turn, rgba=(0.80, 0.05, 0.04, 1.0))
  lamp = p + 0.055 * Rm[:, 2] + 0.02 * Rm[:, 0]
  spec.add_material(name="lamp_mat", rgba=(0.25, 0.27, 0.25, 1.0))  # emits light once pressed
  spec.worldbody.add_geom(name="indicator", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.012, 0.0, 0.0), pos=lamp,
                          material="lamp_mat")
  ring = p + 0.022 * Rm[:, 0]
  spec.worldbody.add_geom(name="collar", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(CAP_R * 1.4, 0.004, 0.0),
                          pos=ring, quat=_mul(q, turn), rgba=(0.55, 0.55, 0.57, 1.0))


def _mul(a, b):
  out = np.zeros(4)
  mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
  return out


# ------------------------------------------------------------------------------------------------ robot: seeing


def _blobs(mask, depth, intr, radius):
  fx, fy, cx, cy = intr
  height, width = mask.shape
  lab, n = ndimage.label(mask)
  for i, sl in enumerate(ndimage.find_objects(lab), start=1):
    ys, xs = np.nonzero(lab[sl] == i)
    if len(ys) < 25:
      continue
    ys, xs = ys + sl[0].start, xs + sl[1].start
    if ys.min() < 2 or xs.min() < 2 or ys.max() > height - 3 or xs.max() > width - 3:
      continue  # cut off by the image border: its middle would be wrong
    z = depth[ys, xs]
    z = z[(z > 0.15) & (z < 4.0)]
    if len(z) < 20:
      continue
    zc = float(np.median(z))
    ev = np.linalg.eigvalsh(np.cov(np.stack((ys, xs))))
    r_major = 2 * math.sqrt(max(ev[1], 0)) * zc / fx
    fill = len(ys) / (4 * np.pi * math.sqrt(max(ev[0] * ev[1], 1e-9)))
    if not (radius[0] < r_major < radius[1] and abs(fill - 1) < 0.2 and ev[0] / ev[1] > 0.15):
      continue
    yield np.array([(xs.mean() + 0.5 - cx) / fx * zc, (ys.mean() + 0.5 - cy) / fy * zc, zc])


def find_button(rgb, depth, intr):
  """Red round things of button size: face centres in the optical frame."""
  r, g, b = (rgb[..., k].astype(np.int32) for k in range(3))
  return list(_blobs(ndimage.binary_opening((r > 55) & (5 * r > 9 * g) & (5 * r > 9 * b)), depth, intr, (0.016, 0.037)))


def lamp_green(rgb, depth, intr) -> list:
  r, g, b = (rgb[..., k].astype(np.int32) for k in range(3))
  return list(_blobs((g > 90) & (2 * g > 3 * r) & (10 * g > 13 * b), depth, intr, (0.006, 0.022)))


# ------------------------------------------------------------------------------------------------ robot: arm


class ArmIK:
  """Right-arm angles for a fingertip position and pointing direction, from the robot's own model."""

  def __init__(self):
    self.m = R.get_spec().compile()
    self.d = mujoco.MjData(self.m)
    self.adr = [int(self.m.joint(n).qposadr[0]) for n in ARM]
    self.dof = [int(self.m.joint(n).dofadr[0]) for n in ARM]
    # only postures the walking policy met in training: outside them it loses its balance (ranges around the rest pose)
    rest = np.array((0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0))
    self.lo = np.maximum(np.array([self.m.joint(n).range[0] for n in ARM]) + 0.03, rest + np.array(ARM_LO_R))
    self.hi = np.minimum(np.array([self.m.joint(n).range[1] for n in ARM]) - 0.03, rest + np.array(ARM_HI_R))
    self.waist = [int(self.m.joint(f"waist_{k}_joint").qposadr[0]) for k in ("yaw", "roll", "pitch")]
    self.body = self.m.body("right_wrist_yaw_link").id

  def solve(self, level_R, waist, target, axis, q0=None):
    """target, axis in the level frame at the pelvis. Returns (q[7], position error m, axis error rad)."""
    m, d = self.m, self.d
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, level_R.flatten())
    axis = axis / np.linalg.norm(axis)
    seeds = [] if q0 is None else [q0]
    seeds += [np.array(s) for s in ((-0.6, -0.3, 0.0, 0.5, 0.0, 0.0, 0.0), (-0.3, -0.6, 0.3, 0.2, 0.0, 0.0, 0.0),
                                    (-1.0, -0.2, -0.3, 0.9, 0.0, 0.0, 0.0), (-1.5, -0.2, 0.3, 1.1, 0.0, 0.0, 0.0),
                                    (-0.2, -0.2, 0.0, -0.2, 0.0, 0.0, 0.0))]
    best = None
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for seed in seeds:
      q = np.clip(seed, self.lo, self.hi).copy()
      for _ in range(150):
        d.qpos[:] = m.qpos0
        d.qpos[:3] = 0.0
        d.qpos[3:7] = quat
        d.qpos[self.waist] = waist
        d.qpos[self.adr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        Rw = d.xmat[self.body].reshape(3, 3)
        tip = d.xpos[self.body] + Rw @ TIP
        ep = target - tip
        ea = np.cross(Rw[:, 0], axis)
        mujoco.mj_jac(m, d, jp, jr, tip, self.body)
        J = np.vstack((jp[:, self.dof], 0.12 * jr[:, self.dof]))
        e = np.concatenate((ep, 0.12 * ea))
        free = np.ones(7, bool)
        for _ in range(4):  # a joint at its limit that wants to go further is left out, the others do its share
          dq = np.zeros(7)
          Jf = J[:, free]
          dq[free] = Jf.T @ np.linalg.solve(Jf @ Jf.T + 1e-4 * np.eye(6), e)
          stuck = free & (((q <= self.lo) & (dq < 0)) | ((q >= self.hi) & (dq > 0)))
          if not stuck.any():
            break
          free &= ~stuck
        q = np.clip(q + np.clip(dq, -0.15, 0.15), self.lo, self.hi)
      perr = float(np.linalg.norm(ep))
      aerr = float(math.acos(np.clip(Rw[:, 0] @ axis, -1, 1)))
      score = perr + 0.02 * aerr
      if best is None or score < best[0]:
        best = (score, q.copy(), perr, aerr)
      if perr < 0.004 and aerr < 0.35:
        break
      if q0 is not None and seed is q0 and perr < 0.012 and aerr < 0.6:
        break  # keep the arm's present posture: jumping to another one would sweep the hand across the panel
    return best[1], best[2], best[3]

  def tip(self, level_R, waist, q):
    m, d = self.m, self.d
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, level_R.flatten())
    d.qpos[:] = m.qpos0
    d.qpos[:3] = 0.0
    d.qpos[3:7] = quat
    d.qpos[self.waist] = waist
    d.qpos[self.adr] = q
    mujoco.mj_kinematics(m, d)
    return d.xpos[self.body] + d.xmat[self.body].reshape(3, 3) @ TIP


__all__ = ["ARM", "ArmIK", "G", "LATERAL", "POINT", "PRESSED", "STAND", "TRAVEL", "add_visuals", "button_frame",
           "button_layout", "find_button", "lamp_green", "physics_spec"]
