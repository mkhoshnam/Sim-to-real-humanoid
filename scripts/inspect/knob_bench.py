"""Selector switch, physics bench: the arm and hand of knob.py push the lever round with the thumb, with the PELVIS FIXED and no
walking. The robot's belief of the switch (position, facing, lever angle) is off by a random error.

  uv run python scripts/inspect/knob_bench.py [--n 42] [--sig 0 0.01 0.015 0.02] [--verbose]

It tests only whether the push works in physics, and how much error they stand. It has no camera, no standing
controller and no body sway, so it is an upper bound for the full round (knob_round.py).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import knob as K  # noqa: E402
import press as PR  # noqa: E402
from g1pp import robot as R  # noqa: E402

FWD, LEFT = K.STAND, K.LATERAL  # m: the switch from the pelvis, as knob_round.py stands
ARM = PR.ARM
HAND = tuple(f"right_hand_{n}_joint" for n in K.HAND_JOINTS)
KD = (1.5, 1.5, 1.5, 1.5, 1.0, 0.5, 0.5)
Q_SIDE = np.array((-0.35, -0.75, 0.0, -0.1, 0.0, 0.0, 0.0))
LEVEL = np.eye(3)


def waist_for(height: float):
  return (-0.25, 0.0, -0.4 if height >= 0.28 else -0.3)


def build(c: np.ndarray) -> mujoco.MjModel:
  """The robot with its pelvis fixed at the origin and the switch at ``c``. Only robot-switch contacts are kept."""
  spec = R.get_spec()
  for j in list(spec.joints):
    if j.type == mujoco.mjtJoint.mjJNT_FREE:
      spec.delete(j)
  spec.body("pelvis").pos = (0, 0, 0)
  for g in spec.geoms:
    g.contype, g.conaffinity = (2, 1) if (g.contype or g.conaffinity) else (0, 0)
  switch = K.physics_spec()
  for g in switch.geoms:
    g.contype, g.conaffinity = 1, 2
    if g.name == "plate":
      g.size = (0.01, 0.25, 0.25)
  spec.attach(switch, frame=spec.worldbody.add_frame(pos=c), prefix="sw/")
  for j in spec.joints:
    if j.name.startswith("sw/"):
      continue
    n = j.name
    kp, kd, eff = 500.0, 30.0, 150.0  # legs: just held
    if n in ARM:
      i = ARM.index(n)
      kp, kd, eff = K.KP[i], KD[i], 25.0 if i < 5 else 5.0
    elif "hand" in n:
      kp, kd, eff = K.FINGER_KP, K.FINGER_KD, 2.45 if "thumb_0" in n else 1.4
    elif n.startswith("left_") and any(k in n for k in ("shoulder", "elbow", "wrist")):
      kp, kd, eff = 60.0, 1.5, 25.0
    act = spec.add_actuator(name="a_" + n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act.set_to_position(kp=kp, kv=kd)
    act.forcerange, act.forcelimited = (-eff, eff), True
    j.armature = max(float(np.atleast_1d(j.armature)[0]), 0.004 if n in ARM else 0.003)
  spec.option.timestep = 0.002
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  return spec.compile()


def trial(ik, c, theta0: float, sig: float, rng, verbose: bool):
  """One attempt. None: out of reach. Otherwise (turned, largest torque on the switch's end stop, turn in deg)."""
  waist = waist_for(c[2])
  m = build(c)
  d = mujoco.MjData(m)
  act = {n: m.actuator("a_" + n).id for n in ARM + HAND}
  adr = [int(m.joint(n).qposadr[0]) for n in ARM]
  for i, k in enumerate(("yaw", "roll", "pitch")):
    d.qpos[m.joint(f"waist_{k}_joint").qposadr[0]] = waist[i]
    d.ctrl[m.actuator(f"a_waist_{k}_joint").id] = waist[i]
  lever = m.joint("sw/turn")
  ql, vl = int(lever.qposadr[0]), int(lever.dofadr[0])
  d.qpos[ql] = math.radians(theta0)
  for name, q in (("shoulder_pitch", 0.2), ("shoulder_roll", 0.25), ("elbow", 1.2)):  # the idle left arm hangs
    d.qpos[m.joint(f"left_{name}_joint").qposadr[0]] = q
    d.ctrl[m.actuator(f"a_left_{name}_joint").id] = q
  d.qpos[adr] = Q_SIDE
  for n, v in zip(HAND, K.PUSH_HAND):
    d.qpos[m.joint(n).qposadr[0]] = v
    d.ctrl[act[n]] = v

  # what the robot believes
  c_hat = c + sig * rng.standard_normal(3)
  yaw = math.radians(4) * rng.standard_normal() * (sig > 0)
  face = np.array((-math.cos(yaw), math.sin(yaw), 0.0))
  angle = theta0 + 3 * rng.standard_normal() * (sig > 0)
  way = -math.copysign(1.0, theta0)
  best = None
  for gamma, lean in ((g, b) for g in K.BAR_SLOPES for b in K.BAR_LEANS):
    def pose(travel, out, q0=None):
      p, R_des = K.push_pose(face, way, gamma, lean, travel, out, ik.offset)
      return ik.pose(LEVEL, waist, c_hat + p, R_des, q0)

    start = K.push_start(angle, way, gamma)
    q_start, e, r = pose(start, K.PUSH_OUT)
    if e >= 0.015 or r >= 0.2:
      continue
    way_in, q, ok = [q_start], q_start, True
    for out in np.linspace(K.PUSH_OUT, K.PRE_OUT, 6)[1:]:
      q, e, r = pose(start, out, q)
      ok &= e < 0.015 and r < 0.2
      way_in.insert(0, q)
    sweep, q, travel = [q_start], q_start, start
    while travel < K.PUSH_TO - 1e-6:
      q_next, e, r = pose(min(travel + 0.01, K.PUSH_TO), K.PUSH_OUT, q)
      if e > 0.015 or r > 0.2 or np.abs(q_next - q).max() > 0.5:
        break
      q, travel = q_next, min(travel + 0.01, K.PUSH_TO)
      sweep.append(q)
    if ok and travel >= K.PUSH_MIN and (best is None or travel > best[0]):
      best = (travel, way_in, sweep, pose(travel, K.PRE_OUT, q)[0], start, gamma, lean)
  if best is None:
    return None
  travel, way_in, sweep, q_back, start, gamma, lean = best
  turn = 100 * (travel - start)  # cm of stroke

  cmd, integ, hand, peak = Q_SIDE.copy(), np.zeros(7), np.array(K.PUSH_HAND), 0.0
  sub = int(0.02 / m.opt.timestep)

  def tick():
    nonlocal peak
    d.ctrl[[act[n] for n in ARM]] = cmd + integ + ik.sag(LEVEL, waist, cmd)
    d.ctrl[[act[n] for n in HAND]] = hand
    for _ in range(sub):
      d.qfrc_applied[vl] = K.detent_torque(d.qpos[ql])
      mujoco.mj_step(m, d)
      if abs(d.qpos[ql]) > math.radians(51):
        peak = max(peak, abs(float(d.qfrc_constraint[vl])))

  def follow(qs, seconds, contact=False, push=False):
    nonlocal cmd, integ
    points = [cmd.copy(), *qs]
    n = int(seconds / 0.02)
    for i in range(n):
      s = min((i + 1) / (0.85 * n), 1.0) * (len(points) - 1)
      k = min(int(s), len(points) - 2)
      goal = points[k] + (points[k + 1] - points[k]) * (s - k)
      cmd = cmd + np.clip(goal - cmd, -0.02, 0.02)  # 1 rad/s, as on the robot
      if not contact or push:  # pushing: the integrator adds the force the soft arm lacks
        lim = K.PUSH_INTEG if push else 0.2
        integ = np.clip(integ + 2.0 * 0.02 * (cmd - d.qpos[adr]), -lim, lim)
      tick()

  follow([way_in[0]], 1.5)
  follow(way_in[1:], 1.2, contact=True)
  b = m.body("right_wrist_yaw_link").id
  target = c_hat + K.push_pose(face, way, gamma, lean, start, K.PUSH_OUT, ik.offset)[0]  # only for the report
  miss = np.round(100 * (d.xpos[b] + d.xmat[b].reshape(3, 3) @ K.PINCH - target), 1).tolist()
  follow(sweep[1:], 2.5, contact=True, push=True)
  for _ in range(15):
    tick()
  turned_to = math.degrees(d.qpos[ql])
  follow([q_back], 1.0, contact=True)
  follow([Q_SIDE], 1.0)
  end = math.degrees(d.qpos[ql])
  if verbose:
    print(f"  height {c[2]:.2f} from {theta0:+.0f}: belief off {np.round(100 * (c_hat - c), 1).tolist()} cm, hand vs belief"
          f" {miss} cm, stroke {turn:.0f} cm (bar {math.degrees(gamma):+.0f}, lean {math.degrees(lean):.0f}), lever {turned_to:+.0f} -> {end:+.0f}", flush=True)
  return abs(end + theta0) < 8, peak, turn


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--n", type=int, default=42)
  ap.add_argument("--sig", type=float, nargs="+", default=[0.0, 0.01, 0.015, 0.02])
  ap.add_argument("--verbose", action="store_true")
  a = ap.parse_args()
  ik = K.KnobIK()
  print(f"switch: detent {K.DETENT} Nm, friction {K.FRICTION} Nm", flush=True)
  for sig in a.sig:
    rng = np.random.default_rng(1)
    res = [trial(ik, np.array((FWD, LEFT, (0.22, 0.27, 0.32)[i % 3])), (-45.0, 45.0)[i % 2], sig, rng, a.verbose)
           for i in range(a.n)]
    done = [r for r in res if r is not None]
    print(f"error {100 * sig:.1f} cm per axis: turned {sum(r[0] for r in done)}/{len(done)}, out of reach {a.n - len(done)},"
          f" largest end-stop torque {max((r[1] for r in done), default=0.0):.2f} Nm", flush=True)


if __name__ == "__main__":
  main()
