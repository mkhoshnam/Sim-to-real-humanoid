"""Passive logger for real-robot trials: G1 low state, right Dex3 state and the commands sent to them, host-timestamped.

UNTESTED: written without the hardware (2026-12-11). It only subscribes; it never publishes a command.

Topics (Unitree SDK2, unitree_hg IDL):
  rt/lowstate          motor q, dq, tau_est (all 29 joints), IMU quaternion / gyro / accelerometer
  rt/arm_sdk           LowCmd the deployment controller sends (arm + waist targets q, kp, kd; weight in motor 29)
  rt/dex3/right/state  Dex3 finger q, dq, tau_est
  rt/dex3/right/cmd    Dex3 finger targets q, kp, kd
Each message is stored with the host wall-clock time (time.time()) at reception (= DDS transport + callback delay
after the robot sampled it; lowstate also keeps the robot's own ms ``tick`` to separate the two): the same clock as
scripts/real/record_d435.py, so camera frames, encoders and commands line up. Run a side-view video on the same
host (or film a clock shown on its screen) for the grasp-trial review.

  python scripts/real/log_robot_state.py --seconds 60 --out output/real/trials/grasp_01.npz [--iface eth0]
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import numpy as np


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--seconds", type=float, default=60.0)
  ap.add_argument("--out", required=True)
  ap.add_argument("--iface", default=None)
  a = ap.parse_args()

  from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
  from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_, LowCmd_, LowState_

  ChannelFactoryInitialize(0, a.iface) if a.iface else ChannelFactoryInitialize(0)
  lock = threading.Lock()
  logs: dict[str, dict[str, list]] = {k: {} for k in ("low", "arm_cmd", "hand", "hand_cmd")}

  def put(name, **arrays):
    with lock:
      d = logs[name]
      for k, v in arrays.items():
        d.setdefault(k, []).append(v)

  def on_low(m):
    ms = m.motor_state
    put("low", t=time.time(), tick=int(getattr(m, "tick", -1)), q=[x.q for x in ms[:29]], dq=[x.dq for x in ms[:29]], tau=[x.tau_est for x in ms[:29]],
        quat=list(m.imu_state.quaternion), gyro=list(m.imu_state.gyroscope), acc=list(m.imu_state.accelerometer))

  def on_arm(m):
    mc = m.motor_cmd
    put("arm_cmd", t=time.time(), q=[x.q for x in mc[:30]], kp=[x.kp for x in mc[:30]], kd=[x.kd for x in mc[:30]])

  def on_hand(m):
    ms = m.motor_state
    put("hand", t=time.time(), q=[x.q for x in ms[:7]], dq=[x.dq for x in ms[:7]], tau=[x.tau_est for x in ms[:7]])

  def on_hand_cmd(m):
    mc = m.motor_cmd
    put("hand_cmd", t=time.time(), q=[x.q for x in mc[:7]], kp=[x.kp for x in mc[:7]], kd=[x.kd for x in mc[:7]])

  subs = []
  for topic, typ, cb in (("rt/lowstate", LowState_, on_low), ("rt/arm_sdk", LowCmd_, on_arm),
                         ("rt/dex3/right/state", HandState_, on_hand), ("rt/dex3/right/cmd", HandCmd_, on_hand_cmd)):
    s = ChannelSubscriber(topic, typ)
    s.Init(cb, 10)
    subs.append(s)
  print(f"logging for {a.seconds:.0f} s ...")
  time.sleep(a.seconds)
  out = {}
  with lock:
    for name, d in logs.items():
      for k, v in d.items():
        out[f"{name}/{k}"] = np.asarray(v)
  Path(a.out).parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(a.out, **out)
  for name in logs:
    t = out.get(f"{name}/t")
    n = 0 if t is None else len(t)
    rate = (n - 1) / (t[-1] - t[0]) if n > 1 else 0.0
    print(f"  {name:9s} {n:7d} messages, {rate:6.1f} Hz")
  print(f"wrote {a.out}")


if __name__ == "__main__":
  main()
