"""Leg odometry from what the G1 has: leg encoders, gyro and the gravity estimate. The lower foot stands on the floor,
so the pelvis moved by as much as that foot moved the other way in the pelvis frame. No foot force sensor is used."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from g1pp import robot as R

LEG = tuple(f"{s}_{j}_joint" for s in ("left", "right") for j in
            ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"))
SOLE = np.array((0.035, 0.0, -0.035))  # middle of the sole in the ankle roll link
LIFT = 0.002  # m: a foot this much higher than the other counts e times less (picked with odom_check.py)


class Odometry:
  def __init__(self):
    self.m = R.get_spec().compile()
    self.d = mujoco.MjData(self.m)
    self.adr = [int(self.m.joint(n).qposadr[0]) for n in LEG]
    self.feet = [self.m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
    self.prev = None

  def update(self, q_leg: np.ndarray, level_R: np.ndarray, dyaw: float) -> np.ndarray:
    """Pelvis displacement (x, y) since the last call, in the level frame of the last call."""
    m, d = self.m, self.d
    d.qpos[:] = m.qpos0
    d.qpos[:3] = 0.0
    d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    d.qpos[self.adr] = q_leg
    mujoco.mj_kinematics(m, d)
    p = [level_R @ (d.xpos[b] + d.xmat[b].reshape(3, 3) @ SOLE) for b in self.feet]
    prev, self.prev = self.prev, p
    if prev is None:
      return np.zeros(2)
    z = np.array([p[i][2] + prev[i][2] for i in range(2)]) / 2
    w = np.exp(-(z - z.min()) / LIFT)
    c, s = math.cos(dyaw), math.sin(dyaw)
    Rz = np.array([[c, -s], [s, c]])
    return sum(w[i] * (prev[i][:2] - Rz @ p[i][:2]) for i in range(2)) / w.sum()
