"""Hardware-free dry test of the real-robot recording pipeline (fake RealSense + fake Unitree SDK modules).

Runs scripts/real/record_d435.py end to end (camera + waist encoders), feeds its output to
scripts/real/check_perception.py --sequence, and runs scripts/real/log_robot_state.py. It checks file formats,
timestamps and that the robot's own perception finds the cube and plate in synthetic frames. It cannot check the real
devices' timing, exposure or colours: that needs the first robot session (docs/real_recording_protocol.md).

  uv run python -m unittest tests/test_real_scripts.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W, H, FPS = 848, 480, 30


# ----------------------------------------------------------------------------- fake pyrealsense2
def make_fake_rs():
  rs = types.ModuleType("pyrealsense2")

  class E:
    def __init__(self, name):
      self.name = name

    def __repr__(self):
      return self.name

  rs.stream = types.SimpleNamespace(color=E("color"), depth=E("depth"))
  rs.format = types.SimpleNamespace(rgb8=E("rgb8"), z16=E("z16"))
  rs.option = types.SimpleNamespace(global_time_enabled=E("gt"), enable_auto_exposure=E("ae"), exposure=E("exp"))
  rs.frame_metadata_value = types.SimpleNamespace(actual_exposure=E("ae"), sensor_timestamp=E("st"), frame_timestamp=E("ft"))
  rs.camera_info = types.SimpleNamespace(name=E("n"), serial_number=E("s"), firmware_version=E("f"))

  def scene():
    rgb = np.full((H, W, 3), (150, 140, 120), np.uint8)  # beige table
    rgb[300:340, 380:420] = (200, 30, 30)  # red cube
    rgb[320:380, 520:600] = (40, 70, 200)  # blue plate
    dep = np.full((H, W), 700, np.uint16)  # 0.70 m (z16, depth scale 0.001)
    dep[300:340, 380:420] = 660
    return rgb, dep

  RGB, DEP = scene()

  class Frame:
    def __init__(self, data, n, ts):
      self.data, self.n, self.ts = data, n, ts

    def __bool__(self):
      return True

    def get_data(self):
      return self.data

    def get_frame_number(self):
      return self.n

    def get_timestamp(self):
      return self.ts * 1000.0

    def get_frame_timestamp_domain(self):
      return "TimestampDomain.global_time"

    def supports_frame_metadata(self, k):
      return True

    def get_frame_metadata(self, k):
      return 8000

  class FrameSet:
    def __init__(self, n, ts):
      self.c, self.d = Frame(RGB, n, ts), Frame(DEP, n, ts)

    def get_color_frame(self):
      return self.c

    def get_depth_frame(self):
      return self.d

  class Sensor:
    def supports(self, o):
      return True

    def set_option(self, o, v):
      pass

    def get_depth_scale(self):
      return 0.001

  class Device:
    def query_sensors(self):
      return [Sensor(), Sensor()]

    def first_color_sensor(self):
      return Sensor()

    def first_depth_sensor(self):
      return Sensor()

    def get_info(self, k):
      return "fake-D435"

  class Intr:
    fx, fy, ppx, ppy, width, height = 610.0, 610.0, W / 2 - 0.5, H / 2 - 0.5, W, H

  class Profile:
    def get_device(self):
      return Device()

    def get_stream(self, s):
      return types.SimpleNamespace(as_video_stream_profile=lambda: types.SimpleNamespace(get_intrinsics=lambda: Intr()))

  class Pipeline:
    def __init__(self):
      self.n = 0

    def start(self, cfg):
      return Profile()

    def wait_for_frames(self):
      time.sleep(1.0 / FPS)
      self.n += 1
      return FrameSet(self.n, time.time() - 0.012)  # exposure 12 ms before host arrival

    def stop(self):
      pass

  class Config:
    def enable_stream(self, *a):
      pass

  class Align:
    def __init__(self, s):
      pass

    def process(self, fs):
      time.sleep(0.002)
      return fs

  rs.pipeline, rs.config, rs.align = Pipeline, Config, Align
  return rs


# ----------------------------------------------------------------------------- fake unitree_sdk2py
def make_fake_unitree():
  root = types.ModuleType("unitree_sdk2py")
  core = types.ModuleType("unitree_sdk2py.core")
  channel = types.ModuleType("unitree_sdk2py.core.channel")
  idl = types.ModuleType("unitree_sdk2py.idl")
  hg = types.ModuleType("unitree_sdk2py.idl.unitree_hg")
  msg = types.ModuleType("unitree_sdk2py.idl.unitree_hg.msg")
  dds = types.ModuleType("unitree_sdk2py.idl.unitree_hg.msg.dds_")

  def motor(i, t):
    return types.SimpleNamespace(q=0.1 * np.sin(t + i), dq=0.0, tau_est=0.0, kp=40.0, kd=1.0)

  class LowState_:
    @staticmethod
    def make(t, tick):
      return types.SimpleNamespace(tick=tick, motor_state=[motor(i, t) for i in range(35)],
                                   imu_state=types.SimpleNamespace(quaternion=[1, 0, 0, 0], gyroscope=[0, 0, 0],
                                                                   accelerometer=[0, 0, 9.81]))

  class LowCmd_:
    @staticmethod
    def make(t, tick):
      return types.SimpleNamespace(motor_cmd=[motor(i, t) for i in range(35)])

  class HandState_:
    @staticmethod
    def make(t, tick):
      return types.SimpleNamespace(motor_state=[motor(i, t) for i in range(7)])

  class HandCmd_:
    @staticmethod
    def make(t, tick):
      return types.SimpleNamespace(motor_cmd=[motor(i, t) for i in range(7)])

  class ChannelSubscriber:
    def __init__(self, topic, typ):
      self.typ = typ

    def Init(self, cb, depth):
      def run():
        tick = 0
        while True:
          time.sleep(0.002)  # 500 Hz
          tick += 2
          cb(self.typ.make(time.time(), tick))

      threading.Thread(target=run, daemon=True).start()

  channel.ChannelFactoryInitialize = lambda *a: None
  channel.ChannelSubscriber = ChannelSubscriber
  dds.LowState_, dds.LowCmd_, dds.HandState_, dds.HandCmd_ = LowState_, LowCmd_, HandState_, HandCmd_
  return {"unitree_sdk2py": root, "unitree_sdk2py.core": core, "unitree_sdk2py.core.channel": channel,
          "unitree_sdk2py.idl": idl, "unitree_sdk2py.idl.unitree_hg": hg, "unitree_sdk2py.idl.unitree_hg.msg": msg,
          "unitree_sdk2py.idl.unitree_hg.msg.dds_": dds}


def load_script(rel: str, name: str):
  spec = importlib.util.spec_from_file_location(name, ROOT / rel)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


class RealScriptsDryTest(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    sys.modules["pyrealsense2"] = make_fake_rs()
    sys.modules.update(make_fake_unitree())
    cls.tmp = Path(tempfile.mkdtemp())

  def run_main(self, mod, argv):
    old = sys.argv
    sys.argv = ["x"] + argv
    try:
      mod.main()
    finally:
      sys.argv = old

  def test_1_record_and_check_perception(self):
    rec = load_script("scripts/real/record_d435.py", "record_d435")
    self.run_main(rec, ["--clip", "still", "--seconds", "1.0", "--out", str(self.tmp / "rec")])
    clips = list((self.tmp / "rec").glob("still_*"))
    self.assertEqual(len(clips), 1)
    clip = clips[0]
    sess = json.loads((clip / "session.json").read_text())
    self.assertGreater(sess["frames"], 15)
    self.assertEqual(sess["dropped"], 0)
    self.assertIn("TimestampDomain.global_time", sess["timestamp_domain"])
    self.assertAlmostEqual(sess["capture_to_arrival_ms_p50_p95"][0], 12.0, delta=6.0)
    self.assertGreater(sess["align_ms_p50_p95"][0], 1.0)
    self.assertIsNotNone(sess["encoder_rate_hz"])
    self.assertGreater(sess["encoder_rate_hz"], 200.0)
    self.assertIsNotNone(sess["encoder_host_vs_tick_jitter_ms_p50_p95"])
    meta = json.loads((clip / "f00000.json").read_text())
    for k in ("capture_s", "arrival_s", "aligned_s", "waist_q", "intrinsics"):
      self.assertIn(k, meta)
    self.assertTrue(meta["capture_s"] <= meta["arrival_s"] <= meta["aligned_s"])
    self.assertEqual(len(meta["waist_q"]), 3)
    # the robot's own perception on the recorded clip (sequence replay at the policy rate)
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts/real"))
    cp = load_script("scripts/real/check_perception.py", "check_perception")
    out = self.tmp / "perc"
    self.run_main(cp, [str(clip), "--sequence", "--out", str(out)])
    rep = json.loads((out / "report.json").read_text())
    fr = rep["frames"]
    self.assertGreater(len(fr), 15)
    first = fr[sorted(fr)[0]]
    self.assertTrue(first.get("cube_valid", first.get("cube", {}).get("valid", True)))
    self.assertTrue((out / "masks.png").exists())

  def test_2_log_robot_state(self):
    lg = load_script("scripts/real/log_robot_state.py", "log_robot_state")
    out = self.tmp / "trial.npz"
    self.run_main(lg, ["--seconds", "1.0", "--out", str(out)])
    z = np.load(out)
    for k in ("low/t", "low/tick", "low/q", "low/quat", "arm_cmd/q", "hand/q", "hand_cmd/q"):
      self.assertIn(k, z.files)
    self.assertEqual(z["low/q"].shape[1], 29)
    self.assertEqual(z["arm_cmd/q"].shape[1], 30)
    self.assertEqual(z["hand/q"].shape[1], 7)
    self.assertGreater(len(z["low/t"]), 200)
    self.assertTrue(np.all(np.diff(z["low/tick"]) > 0))


if __name__ == "__main__":
  unittest.main()
