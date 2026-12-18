"""Unit tests of the runtime safety monitor (CPU): uv run python -m unittest tests.test_safety"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import torch

from g1pp import safety as S

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("waist_yaw_joint", "waist_pitch_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
         "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
         "right_wrist_yaw_joint")


def make(mode="enforce", n=2, fk=None, **kw):
  nj = len(NAMES)
  cfg = S.SafetyCfg(NAMES, [-1.0] * nj, [1.0] * nj, [2.0] * nj, [10.0] * nj, [0.3] * nj, cmd_step_max=[0.05] * nj,
                    n_speed=2, n_torque=3, n_track=3, grace_steps=0, **kw)
  return S.SafetyMonitor(cfg, fk, n, "cpu", mode=mode)


UP = torch.tensor([[0.0, 0.0, -1.0]] * 2)  # gravity in the body frame, standing upright
OK_AGE = torch.tensor([0.05, 0.05])


class TestSafety(unittest.TestCase):
  def test_limit_and_slew(self):
    m = make()
    q = torch.zeros(2, 9)
    cmd = torch.zeros(2, 9)
    cmd[0, 0] = 5.0  # far beyond the limit and the slew step
    out, fl = m.step(q, q, q, cmd, UP, OK_AGE)
    self.assertAlmostEqual(float(out[0, 0]), 0.05, places=6)
    self.assertTrue(fl[0] & S.LIMIT and not fl[1] & S.LIMIT)
    self.assertEqual(int(m.latched.sum()), 0)

  def test_torque_latch_holds_measured_pose(self):
    m = make()
    q = torch.full((2, 9), 0.2)
    tau = torch.zeros(2, 9)
    tau[1, 3] = 20.0
    for k in range(3):
      out, fl = m.step(q, torch.zeros_like(q), tau, q, UP, OK_AGE)
    self.assertTrue(m.latched[1] & S.TORQUE and m.latched[0] == 0)
    # after the latch the target stays at the measured pose of the fault even if the policy asks for more
    out, _ = m.step(q + 0.5, torch.zeros_like(q), torch.zeros_like(q), q + 0.04, UP, OK_AGE)
    self.assertTrue(torch.allclose(out[1], q[1]))
    self.assertTrue(torch.allclose(out[0], q[0] + 0.04))
    m.clear(torch.tensor([1]))
    self.assertEqual(int(m.latched[1]), 0)

  def test_short_spike_does_not_latch(self):
    m = make()
    q = torch.zeros(2, 9)
    tau = torch.zeros(2, 9)
    tau[0, 0] = 50.0
    m.step(q, q, tau, q, UP, OK_AGE)
    m.step(q, q, torch.zeros_like(tau), q, UP, OK_AGE)
    m.step(q, q, tau, q, UP, OK_AGE)
    self.assertEqual(int(m.latched.sum()), 0)

  def test_grace_period(self):
    m = make()
    m.cfg.grace_steps = 5
    q = torch.zeros(2, 9)
    tau = torch.full((2, 9), 50.0)
    for _ in range(5):
      m.step(q, q, tau, q, UP, OK_AGE)
    self.assertEqual(int(m.latched.sum()), 0)  # still in the grace period
    for _ in range(3):
      m.step(q, q, tau, q, UP, OK_AGE)
    self.assertTrue((m.latched & S.TORQUE).all())

  def test_camera_hold_and_resume(self):
    m = make()
    q = torch.zeros(2, 9)
    m.step(q, q, q, q + 0.01, UP, OK_AGE)
    stale = torch.tensor([1.0, 0.05])
    out, fl = m.step(q, q, q, q + 0.05, UP, stale)
    self.assertTrue(fl[0] & S.CAMERA)
    self.assertTrue(torch.allclose(out[0], q[0] + 0.01))  # held
    self.assertTrue(torch.allclose(out[1], q[1] + 0.05))
    out, fl = m.step(q, q, q, q + 0.05, UP, OK_AGE)  # fresh frames again: resumes (no latch)
    self.assertTrue(torch.allclose(out[0], q[0] + 0.05))
    self.assertEqual(int(m.latched.sum()), 0)

  def test_tilt_and_estop(self):
    m = make()
    q = torch.zeros(2, 9)
    a = 0.5
    g = torch.tensor([[math.sin(a), 0.0, -math.cos(a)], [0.0, 0.0, -1.0]])
    _, fl = m.step(q, q, q, q, g, OK_AGE, estop=torch.tensor([False, True]))
    self.assertTrue(m.latched[0] & S.TILT and m.latched[1] & S.ESTOP)

  def test_observe_passes_through(self):
    m = make(mode="observe")
    q = torch.zeros(2, 9)
    cmd = torch.full((2, 9), 3.0)
    out, fl = m.step(q, q, torch.full((2, 9), 99.0), cmd, UP, OK_AGE)
    self.assertTrue(torch.equal(out, cmd))
    self.assertTrue((fl & S.LIMIT).all())

  def test_tilt_from_quat(self):
    a = 0.3
    quat = torch.tensor([[math.cos(a / 2), math.sin(a / 2), 0.0, 0.0]])  # roll by a
    g = S.tilt_from_quat(quat)
    self.assertAlmostEqual(float(torch.acos(-g[0, 2])), a, places=5)

  def test_fk_matches_mujoco_and_workspace(self):
    import mujoco
    import numpy as np

    path = str(ROOT / "assets/g1_dex3/g1_dex3.xml")
    ch = S.Chain.from_mjcf(path, points={"wrist": "right_wrist_roll_link"})
    fk = S.ChainFK(ch, NAMES)
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    qs = []
    for n in NAMES:
      j = m.joint(n)
      v = rng.uniform(*m.jnt_range[j.id]) * 0.5
      qs.append(v)
      d.qpos[m.jnt_qposadr[j.id]] = v
    mujoco.mj_kinematics(m, d)
    ref = d.site_xpos[m.site("right_grasp").id] - d.xpos[m.body("pelvis").id]
    out = fk(torch.tensor([qs], dtype=torch.float32))["site"][0].numpy()
    self.assertLess(float(np.abs(out - ref).max()), 1e-5)
    # table keep-out: a target with the site below the floor beyond the edge is rejected (last safe target kept)
    mon = make(fk=fk, n=1, floor_x=-10.0, floor_z=float(out[2]) + 0.01)
    q = torch.tensor([qs], dtype=torch.float32)
    mon.cfg.box_min, mon.cfg.box_max = (-9, -9, -9), (9, 9, 9)
    mon.box_min, mon.box_max = torch.full((3,), -9.0), torch.full((3,), 9.0)
    mon.step(q, torch.zeros_like(q), torch.zeros_like(q), q, UP[:1], OK_AGE[:1])
    self.assertTrue(torch.allclose(mon.last_safe, q))  # first call: the measured pose is the reference


if __name__ == "__main__":
  unittest.main()
