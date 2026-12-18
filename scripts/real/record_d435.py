"""Record timestamped D435 colour + aligned depth (+ G1 waist encoders) for scripts/real/check_perception.py --sequence.

UNTESTED: written without the hardware (2026-12-11). Check the first recording with --dry_check before trusting it.

Runs on the robot PC (or a laptop on the robot network). It never commands the robot: it only reads the camera and,
optionally, the Unitree low-level state (``rt/lowstate``) for the waist encoders. Clips (docs/real_recording_protocol.md):

  still          robot standing still, cube and plate still                 (noise floor, static bias, rest velocity)
  cube_moving    robot still, cube pushed by hand / stick                    (velocity estimate vs speed)
  waist_sweep    cube fixed, the waist moved by the operator's own controller (frame/encoder alignment, ego-motion)
  occlusion      hand moved in front of / around the cube                    (lost / partial detections)

Output (one folder per clip): <name>_color.png (RGB, aligned), <name>_depth.png (uint16 mm, aligned to colour),
<name>.json with capture_s, arrival_s (both on the host wall clock, seconds), waist_q [yaw, roll, pitch] interpolated
at capture_s, intrinsics of the colour stream, frame number, exposure; plus session.json (device, stream settings,
timestamp domain, dropped frames, encoder rate).

  python scripts/real/record_d435.py --clip still --seconds 20 --out output/real/rec [--iface eth0] [--no_robot]
         [--width 848 --height 480 --fps 30] [--manual_exposure 8000]

Deploy settings by default: auto-exposure on (as on the robot), 16:9 colour, depth aligned to colour. Frames are kept
in memory and written after the clip so disk writes cannot drop frames.
"""

from __future__ import annotations

import argparse
import bisect
import json
import threading
import time
from pathlib import Path

import numpy as np

G1_WAIST_IDX = (12, 13, 14)  # waist yaw, roll, pitch in the G1 29-DoF low-state motor array


class WaistLog:
  """Background subscriber: (host time, waist q) ring buffer from Unitree rt/lowstate."""

  def __init__(self, iface: str | None, maxlen: int = 20000):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    ChannelFactoryInitialize(0, iface) if iface else ChannelFactoryInitialize(0)
    self.t: list[float] = []
    self.q: list[list[float]] = []
    self.tick: list[int] = []  # robot-side LowState tick (ms counter), to separate DDS jitter from host scheduling
    self.maxlen = maxlen
    self.lock = threading.Lock()
    self.sub = ChannelSubscriber("rt/lowstate", LowState_)
    self.sub.Init(self._cb, 10)

  def _cb(self, msg) -> None:
    now = time.time()  # host receive time (includes DDS transport + callback scheduling: not the sample time)
    q = [float(msg.motor_state[i].q) for i in G1_WAIST_IDX]
    tick = int(getattr(msg, "tick", -1))
    with self.lock:
      self.t.append(now)
      self.q.append(q)
      self.tick.append(tick)
      if len(self.t) > self.maxlen:
        k = len(self.t) - self.maxlen
        del self.t[:k], self.q[:k], self.tick[:k]

  def tick_jitter_ms(self) -> list[float] | None:
    """p50 / p95 of |host receive interval - robot tick interval| (ms): how much host stamping blurs sample times."""
    with self.lock:
      if len(self.t) < 3 or self.tick[0] < 0:
        return None
      dt_h = np.diff(np.array(self.t)) * 1000.0
      dt_r = np.diff(np.array(self.tick, dtype=np.float64))
      return np.percentile(np.abs(dt_h - dt_r), [50, 95]).tolist()

  def at(self, ts: float) -> tuple[list[float] | None, float]:
    """Waist q linearly interpolated at host time ts, and the gap (s) to the nearest sample."""
    with self.lock:
      if len(self.t) < 2:
        return None, float("inf")
      i = bisect.bisect_left(self.t, ts)
      if i <= 0 or i >= len(self.t):
        j = 0 if i <= 0 else len(self.t) - 1
        return self.q[j], abs(self.t[j] - ts)
      t0, t1 = self.t[i - 1], self.t[i]
      w = (ts - t0) / max(t1 - t0, 1e-9)
      q = [a + w * (b - a) for a, b in zip(self.q[i - 1], self.q[i])]
      return q, min(ts - t0, t1 - ts)

  def rate_hz(self) -> float:
    with self.lock:
      return (len(self.t) - 1) / max(self.t[-1] - self.t[0], 1e-9) if len(self.t) > 1 else 0.0


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--clip", required=True, choices=["still", "cube_moving", "waist_sweep", "occlusion", "other"])
  ap.add_argument("--seconds", type=float, default=20.0)
  ap.add_argument("--out", default="output/real/rec")
  ap.add_argument("--width", type=int, default=848)
  ap.add_argument("--height", type=int, default=480)
  ap.add_argument("--fps", type=int, default=30)
  ap.add_argument("--manual_exposure", type=float, default=None, help="us; default: auto-exposure (deploy setting)")
  ap.add_argument("--iface", default=None, help="network interface of the robot (Unitree DDS)")
  ap.add_argument("--no_robot", action="store_true", help="no encoder subscriber; waist_q from --waist")
  ap.add_argument("--waist", type=float, nargs=3, default=(0.0, 0.0, 0.0))
  ap.add_argument("--note", default="", help="free text (cube colour, lighting, distance...) stored in session.json")
  ap.add_argument("--dry_check", action="store_true", help="2 s test: print timestamp domain, rates, delays; no files")
  a = ap.parse_args()
  assert abs(a.width / a.height - 16 / 9) < 0.02, "the policy's perception expects a 16:9 colour stream"

  import pyrealsense2 as rs

  waist = None if a.no_robot else WaistLog(a.iface)
  pipe, cfg = rs.pipeline(), rs.config()
  cfg.enable_stream(rs.stream.color, a.width, a.height, rs.format.rgb8, a.fps)
  cfg.enable_stream(rs.stream.depth, a.width, a.height, rs.format.z16, a.fps)
  prof = pipe.start(cfg)
  dev = prof.get_device()
  for s in dev.query_sensors():  # host-clock timestamps for every frame (RealSense "global time")
    if s.supports(rs.option.global_time_enabled):
      s.set_option(rs.option.global_time_enabled, 1)
  color_sensor = dev.first_color_sensor()
  if a.manual_exposure is not None:
    color_sensor.set_option(rs.option.enable_auto_exposure, 0)
    color_sensor.set_option(rs.option.exposure, a.manual_exposure)
  else:
    color_sensor.set_option(rs.option.enable_auto_exposure, 1)
  depth_scale = dev.first_depth_sensor().get_depth_scale()
  align = rs.align(rs.stream.color)
  intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
  K = {"fx": intr.fx, "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy, "width": intr.width, "height": intr.height}

  for _ in range(30):  # let auto-exposure settle
    pipe.wait_for_frames()
  dur = 2.0 if a.dry_check else a.seconds
  frames, domains, t_end = [], set(), time.time() + dur
  while time.time() < t_end:
    fs = pipe.wait_for_frames()
    arrival = time.time()  # frameset handed to the host (before alignment)
    fs = align.process(fs)
    aligned = time.time()  # after depth-to-colour alignment (what perception can start from)
    c, d = fs.get_color_frame(), fs.get_depth_frame()
    if not c or not d:
      continue
    domains.add(str(c.get_frame_timestamp_domain()))
    capture = c.get_timestamp() / 1000.0  # ms -> s; host clock when global time is on
    md = {}
    for key, name in ((rs.frame_metadata_value.actual_exposure, "exposure_us"),
                      (rs.frame_metadata_value.sensor_timestamp, "sensor_timestamp_us"),
                      (rs.frame_metadata_value.frame_timestamp, "frame_timestamp_us")):
      if c.supports_frame_metadata(key):
        md[name] = int(c.get_frame_metadata(key))
    rgb = None if a.dry_check else np.asanyarray(c.get_data()).copy()
    dep = None if a.dry_check else (np.asanyarray(d.get_data()).astype(np.float32) * depth_scale * 1000.0)
    frames.append({"n": c.get_frame_number(), "capture_s": capture, "arrival_s": arrival, "aligned_s": aligned, "md": md,
                   "rgb": rgb,
                   "dep": dep})
  pipe.stop()

  delays = np.array([f["arrival_s"] - f["capture_s"] for f in frames]) * 1000.0
  align_ms = np.array([f["aligned_s"] - f["arrival_s"] for f in frames]) * 1000.0
  nums = np.array([f["n"] for f in frames])
  dropped = int(np.sum(np.diff(nums) - 1)) if len(nums) > 1 else 0
  info = {"clip": a.clip, "note": a.note, "frames": len(frames), "dropped": dropped,
          "timestamp_domain": sorted(domains), "capture_to_arrival_ms_p50_p95": np.percentile(delays, [50, 95]).tolist()
          if len(delays) else None, "align_ms_p50_p95": np.percentile(align_ms, [50, 95]).tolist() if len(align_ms) else None,
          "delay_note": "capture->arrival->aligned only; perception, policy inference, command transport and the motor "
                        "response are NOT included (measure them on the robot: protocol section B)",
          "fps_measured": (len(frames) - 1) / max(frames[-1]["capture_s"] - frames[0]["capture_s"], 1e-9)
          if len(frames) > 1 else 0.0, "intrinsics": K, "stream": [a.width, a.height, a.fps],
          "auto_exposure": a.manual_exposure is None, "manual_exposure_us": a.manual_exposure,
          "device": {"name": dev.get_info(rs.camera_info.name), "serial": dev.get_info(rs.camera_info.serial_number),
                     "firmware": dev.get_info(rs.camera_info.firmware_version)},
          "encoder_rate_hz": waist.rate_hz() if waist else None,
          "encoder_host_vs_tick_jitter_ms_p50_p95": waist.tick_jitter_ms() if waist else None, "clock": "host wall clock (time.time), seconds"}
  if "TimestampDomain.global_time" not in info["timestamp_domain"]:
    print("WARNING: frames are not in the global-time domain; capture_s is NOT on the host clock: fix before use")
  print(json.dumps({k: v for k, v in info.items() if k != "intrinsics"}, indent=1))
  if a.dry_check:
    return

  import imageio.v2 as iio

  out = Path(a.out) / f"{a.clip}_{time.strftime('%Y%m%d_%H%M%S')}"
  out.mkdir(parents=True, exist_ok=True)
  gaps = []
  for i, f in enumerate(frames):
    name = f"f{i:05d}"
    if waist is not None:
      q, gap = waist.at(f["capture_s"])
      gaps.append(gap)
    else:
      q = list(a.waist)
    iio.imwrite(out / f"{name}_color.png", f["rgb"])
    iio.imwrite(out / f"{name}_depth.png", np.clip(f["dep"], 0, 65535).astype(np.uint16))
    meta = {"capture_s": f["capture_s"], "arrival_s": f["arrival_s"], "aligned_s": f["aligned_s"], "waist_q": q, "intrinsics": K,
            "frame_number": f["n"], **f["md"]}
    (out / f"{name}.json").write_text(json.dumps(meta))
  if gaps:
    info["encoder_gap_ms_p50_max"] = [float(np.median(gaps) * 1000), float(np.max(gaps) * 1000)]
  (out / "session.json").write_text(json.dumps(info, indent=1))
  print(f"wrote {len(frames)} frames to {out}\nnext: uv run python scripts/real/check_perception.py {out} --sequence "
        f"--calib <camera_calib.json> --out output/real/{out.name}")


if __name__ == "__main__":
  main()
