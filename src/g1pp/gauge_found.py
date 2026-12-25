"""Gauge reading with learned seeing (step 57): the finder places the dial, then the trained needle reader reads it.

Same interface as ``gauge_net`` / ``gauge3``, so the same test scripts run it. Robot code: camera colour + depth,
"up" from IMU and waist encoders, the operator's scale angles. No simulator data.

  camera frame (1280x720) -> finder on the 320x180 version -> dial pixels -> their 3D points (depth) -> a plane fit and
  the disc's middle and size -> ``gauge_net`` flattens the dial and reads the needle.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from g1pp import finder as FD
from g1pp import gauge3 as G3
from g1pp import gauge_net as GN
from g1pp.gauge_net import Gates, GaugeSpec, camera_up  # noqa: F401

STEP = 4  # 1280x720 -> 320x180 for the finder
NEEDLE = FD.WEIGHTS.with_name("needle.pt")  # the needle reader retrained on finder-placed dials; else gauge_net's
_FINDER: dict = {}
_READER: dict = {}


def _net() -> GN.NeedleNet:
  """The needle reader and its "not sure" line."""
  if "net" not in _READER:
    ck = torch.load(NEEDLE if NEEDLE.exists() else GN.WEIGHTS, map_location="cpu", weights_only=False)
    net = GN.NeedleNet()
    net.load_state_dict(ck["model"])
    net.eval()
    _READER["net"], _READER["min_conf"] = net, ck.get("min_conf", 0.9)
  return _READER["net"]


def accept(r: dict | None, g: Gates = Gates()) -> bool:
  if r is None:
    return False
  _net()
  need = _READER["min_conf"] if g.min_conf is None else g.min_conf
  return r["radius_px"] >= g.min_radius_px and r["view_deg"] <= g.max_view_deg and r["conf"] >= need


def _finder() -> FD.Finder:
  if "f" not in _FINDER:
    _FINDER["f"] = FD.Finder()
  return _FINDER["f"]


def find_dial(rgb: np.ndarray, depth: np.ndarray, intr, threshold: float = 0.5):
  """(centre [3] in the camera frame, radius m, unit normal) of the strongest dial in the frame, or None."""
  h, w = depth.shape
  small = rgb[: h // STEP * STEP, : w // STEP * STEP].astype(np.float32)
  small = small.reshape(h // STEP, STEP, w // STEP, STEP, 3).mean((1, 3))
  d = torch.from_numpy(depth[STEP // 2 :: STEP, STEP // 2 :: STEP].astype(np.float32).copy())[None]
  prob = _finder().probabilities(torch.from_numpy(small)[None], d)[:, 1]
  fx, fy, cx, cy = intr
  dh, dw = d.shape[1:]
  u = (torch.arange(dw) * STEP + STEP // 2 + 0.5 - cx) / fx
  v = (torch.arange(dh) * STEP + STEP // 2 + 0.5 - cy) / fy
  rays = (u[None].expand(dh, -1), v[:, None].expand(-1, dw))
  mask = FD.pick(prob, d, rays, threshold, radius=0.13)[0].numpy()
  if mask.sum() < 40:
    return None
  full = np.kron(mask, np.ones((STEP, STEP), bool))
  yx = np.argwhere(full[:h, :w])
  z = depth[yx[:, 0], yx[:, 1]]
  good = (z > 0.1) & (z < 4.0)
  if good.sum() < 200:
    return None
  pts = G3._rays(yx[good], intr) * z[good, None]
  n, p0 = G3._plane(pts)
  pts = pts[np.abs((pts - p0) @ n) < 0.006]
  if len(pts) < 200:
    return None
  u_ax = np.cross(n, (0.0, 0.0, 1.0) if abs(n[2]) < 0.9 else (0.0, 1.0, 0.0))
  u_ax /= np.linalg.norm(u_ax)
  v_ax = np.cross(n, u_ax)
  centre = pts.mean(0)
  half = []
  for axis in (u_ax, v_ax):  # the middle of the disc's extent, not the mean of the pixels
    lo, hi = np.percentile((pts - centre) @ axis, (0.5, 99.5))
    centre = centre + axis * (lo + hi) / 2
    half.append((hi - lo) / 2)
  return centre, float(np.mean(half)), n


def read_gauge(rgb: np.ndarray, depth: np.ndarray, intr, up: np.ndarray, spec: GaugeSpec, tries: int = 8):
  """Best dial in the frame, or None. Same arguments and keys as ``gauge_net.read_gauge``."""
  found = find_dial(rgb, depth, intr)
  if found is None:
    return None
  centre, radius, n = found
  crop = GN.dial_crop(rgb, depth, intr, up, centre, radius)
  if crop is None:
    return None
  net = _net()
  with torch.no_grad():
    img = torch.from_numpy(crop).permute(2, 0, 1)[None].float() / 255
    frac, conf = GN.decode(net(img, GN.spec_features([spec.start_deg], [spec.sweep_deg])))
  view = math.degrees(math.acos(np.clip(-(n @ (centre / np.linalg.norm(centre))), -1, 1)))
  return {"value": float(spec.vmin + float(frac[0]) * (spec.vmax - spec.vmin)), "conf": float(conf[0]),
          "centre": centre, "radius_m": radius, "radius_px": float(intr[0] * radius / centre[2]), "view_deg": view}
