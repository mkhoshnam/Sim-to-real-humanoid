"""Sensor-only timing regressions. Run with python -m unittest discover -s tests."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import imageio.v2 as iio
import numpy as np
import torch

from g1pp.perception import RGBDTracker, SimRGBDStream


class CameraTimingTest(unittest.TestCase):
  def test_delayed_packets_and_partial_reset(self):
    tracker = RGBDTracker(2, "cpu", 0.02)
    stream = SimRGBDStream(tracker, 2, (0, 3))
    ids = torch.arange(2)
    stream.reset(ids)
    stream.latency[:] = torch.tensor([0, 3])
    both = torch.tensor([True, True])

    def tick(i, frame_ok=both):
      if not stream.capture_due:
        return stream.update()
      xyz = torch.full((2, 3), float(i + 1))
      return stream.update(((xyz, both), (2 * xyz, both)), frame_ok)

    out = tick(0)
    self.assertEqual(out.shape, (2, 10))
    self.assertEqual(out[:, 3].tolist(), [1, 0])
    self.assertEqual(out[:, 8].tolist(), [1, 0])
    tick(1)
    tick(2)
    out = tick(3)
    self.assertEqual(out[:, 0].tolist(), [3, 1])
    self.assertEqual(out[:, 5].tolist(), [6, 2])
    stream.reset(ids[1:])
    stream.latency[1] = 3
    for i in range(4, 7):
      out = tick(i)
      self.assertEqual(out[1, 3].item(), 0)
    out = tick(7)
    self.assertEqual(out[1, 0].item(), 5)
    out = tick(8, torch.tensor([False, True]))
    self.assertEqual(out[0, 0].item(), 7)
    self.assertEqual(out[0, 3].item(), 1)
    self.assertAlmostEqual(out[0, 4].item(), 0.04)

  def test_exposure_interval_occlusion_and_reordering(self):
    tr = RGBDTracker(1, "cpu", 0.02, cube_velocity=True, vel_alpha=1.0)

    def update(t, x, detected=True, arrived=True):
      pos = torch.tensor([[x, 0., 0.]])
      return tr.update((pos, torch.tensor([detected])), (pos, torch.tensor([True])),
                       torch.tensor([t], dtype=torch.float64), torch.tensor([arrived]))[0]

    self.assertEqual(update(1, 0.).shape, (13,))
    update(0, 0., arrived=False)
    obs = update(1.08, .04)
    self.assertAlmostEqual(obs[10].item(), 0.5)
    for i, t in enumerate([1.08, 1.04], 1):
      obs = update(t, 7.)
      self.assertAlmostEqual(obs[0].item(), 0.04)
      self.assertAlmostEqual(obs[4].item(), i * .02)
    obs = update(1.12, 0., detected=False)
    self.assertEqual(obs[[3, 8]].tolist(), [0., 1.])
    for _ in range(13):
      obs = update(0, 0., arrived=False)
    self.assertEqual(obs[10:].tolist(), [0.] * 3)
    self.assertEqual(update(1.42, 0.1)[10:].tolist(), [0.] * 3)

  def test_recorded_frames_with_only_camera_and_encoders(self):
    with tempfile.TemporaryDirectory() as tmp:
      folder = Path(tmp)
      rgb = np.zeros((72, 128, 3), dtype=np.uint8)
      rgb[25:35, 40:50, 0] = 220
      rgb[25:45, 70:90, 2] = 220
      depth = np.full((72, 128), 600, dtype=np.uint16)
      for i, (capture, arrival) in enumerate([(0., .05), (.04, .09), (.08, .11)]):
        image = rgb.copy()
        if i == 2:
          image[..., 0] = 0
        iio.imwrite(folder / f"{i}_color.png", image)
        iio.imwrite(folder / f"{i}_depth.png", depth)
        (folder / f"{i}.json").write_text(json.dumps(dict(
          capture_s=capture, arrival_s=arrival, waist_q=[0.] * 3,
          intrinsics=dict(fx=92, fy=92, cx=63.5, cy=35.5))))
      script = Path(__file__).resolve().parents[1] / "scripts/real/check_perception.py"
      subprocess.run([sys.executable, str(script), tmp, "--sequence", "--out", tmp],
                     check=True, capture_output=True)
      seq = json.loads((folder / "report.json").read_text())["sequence"]
      self.assertAlmostEqual(seq["arrival_delay_ms_p50_p95"][0], 50.)
      obs = np.array([tick["objects"] for tick in seq["ticks"]])
      self.assertEqual(obs.shape, (7, 13))
      np.testing.assert_equal(obs[:, 3], [0, 0, 0, 1, 1, 1, 0])
      np.testing.assert_equal(obs[:, 8], [0, 0, 0, 1, 1, 1, 1])
      np.testing.assert_allclose(obs[-1, :3], obs[-2, :3])
      np.testing.assert_allclose(obs[:, 10:], 0.)
      # Optional tape references belong to the scoring report only.
      for i in range(3):
        path = folder / f"{i}.json"
        meta = json.loads(path.read_text())
        meta.update(cube_pelvis=[10, 10, 10], plate_pelvis=[-10, -10, -10])
        path.write_text(json.dumps(meta))
      subprocess.run([sys.executable, str(script), tmp, "--sequence", "--out", tmp],
                     check=True, capture_output=True)
      scored = json.loads((folder / "report.json").read_text())
      self.assertGreater(scored["frames"]["0"]["cube"]["error_vs_tape_m"], 10.)
      self.assertEqual(seq, scored["sequence"])
