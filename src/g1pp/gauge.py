"""Read a round dial gauge from one head-camera frame. Runs on the robot and in simulation (NumPy / SciPy only).

Inputs, all available on the G1: colour image, depth image aligned to it, camera intrinsics, the "up" direction in the
camera frame (IMU gravity + waist encoders + camera mount) and the gauge's scale (``GaugeSpec``, given by the operator).
No training, no simulator labels, no poses.

Method: (1) find the dial as a bright, elliptical region with a darker surround; (2) fit its plane to the depth and fit
a circle to its outline on that plane; (3) sample rays from the centre on that plane and take the darkest one as the
needle; (4) convert the angle to a value. ``accept`` decides whether the reading can be trusted, from image quality only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

LEVELS = (40, 60, 80, 100, 120, 140, 160, 180, 200, 215)  # brightness thresholds tried for the dial face
MIN_TICKS = 4  # dark marks on the scale ring needed to call a disc a gauge
TICK_DARK = 0.9  # a mark is this much darker than the ring around it
NEEDLE_LIFTS = (0.0, 0.0015, 0.003, 0.0045, 0.006)  # m, needle height above the face that is tried


@dataclass(frozen=True)
class GaugeSpec:
  """What the operator knows about the instrument. Angles as seen facing it, counter-clockwise from "right"."""

  vmin: float
  vmax: float
  start_deg: float = 225.0  # needle angle at vmin
  sweep_deg: float = 270.0  # clockwise from there to vmax


def camera_up(waist_q, gravity) -> np.ndarray:
  """Unit "up" vector in the optical frame from measured waist (yaw, roll, pitch) and IMU gravity (pelvis frame)."""
  import torch

  from g1pp import perception as P

  r = P.optical_to_pelvis_rotation(torch.as_tensor(np.asarray(waist_q, np.float32))[None])[0].numpy()
  up = r.T @ -np.asarray(gravity, float)
  return up / np.linalg.norm(up)


def _candidates(lum: np.ndarray, min_px: int = 700):
  """Bright elliptical regions with a darker surround: (score, mask, slice)."""
  H, W = lum.shape
  for level in LEVELS:
    lab, n = ndimage.label(lum > level)
    if n == 0:
      continue
    sizes = np.bincount(lab.ravel())
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
      h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
      if not (min_px <= sizes[i] and h >= 30 and w >= 30 and h < 0.9 * H and w < 0.9 * W):
        continue
      if sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == W:
        continue  # cut off by the image edge
      pad = 6
      big = (slice(max(sl[0].start - pad, 0), min(sl[0].stop + pad, H)),
             slice(max(sl[1].start - pad, 0), min(sl[1].stop + pad, W)))
      mask = ndimage.binary_fill_holes(lab[big] == i)
      yx = np.argwhere(mask)
      area = len(yx)
      ev = np.linalg.eigvalsh(np.cov(yx.T))
      if ev[0] <= 0:
        continue
      fill = area / (4 * np.pi * np.sqrt(ev[0] * ev[1]))  # 1 for a filled ellipse
      ratio = np.sqrt(ev[0] / ev[1])
      if abs(fill - 1) > 0.06 or ratio < 0.35:
        continue
      ring = ndimage.binary_dilation(mask, iterations=5) & ~ndimage.binary_dilation(mask, iterations=1)
      if ring.sum() == 0:
        continue
      crop = lum[big]
      contrast = (np.percentile(crop[mask], 75) - np.median(crop[ring])) / 255.0
      if contrast < 0.08:
        continue
      yield 1 - 8 * abs(fill - 1) + contrast, mask, big


def _sample(img: np.ndarray, pts: np.ndarray, intr) -> np.ndarray:
  """Bilinear sample of a 2-D image at the projection of 3-D points (optical frame)."""
  fx, fy, cx, cy = intr
  u = fx * pts[..., 0] / pts[..., 2] + cx
  v = fy * pts[..., 1] / pts[..., 2] + cy
  return ndimage.map_coordinates(img, [v - 0.5, u - 0.5], order=1, mode="nearest")


def _read_candidate(mask, big, rgb, depth, intr, up, spec):
  fx, fy, cx, cy = intr
  yx = np.argwhere(mask) + [big[0].start, big[1].start]
  z = depth[yx[:, 0], yx[:, 1]]
  good = (z > 0.1) & (z < 4.0)
  if good.sum() < 200:
    return None
  rays = np.stack(((yx[:, 1] + 0.5 - cx) / fx, (yx[:, 0] + 0.5 - cy) / fy, np.ones(len(yx))), 1)
  P3 = rays[good] * z[good, None]
  # plane: n . p = d, refit once without the outliers (glass, needle, depth noise)
  keep = np.ones(len(P3), bool)
  for _ in range(2):
    c0 = P3[keep].mean(0)
    n = np.linalg.svd(P3[keep] - c0, full_matrices=False)[2][2]
    res = (P3 - c0) @ n
    keep = np.abs(res) < max(3 * np.median(np.abs(res)), 0.003)
  if n[2] > 0:
    n = -n  # towards the camera
  d = n @ c0
  u_ax = up - (up @ n) * n
  if np.linalg.norm(u_ax) < 0.2:
    return None
  u_ax /= np.linalg.norm(u_ax)
  r_ax = np.cross(u_ax, n)
  # outline on the plane, then a circle through it
  edge = np.argwhere(mask & ~ndimage.binary_erosion(mask)) + [big[0].start, big[1].start]
  er = np.stack(((edge[:, 1] + 0.5 - cx) / fx, (edge[:, 0] + 0.5 - cy) / fy, np.ones(len(edge))), 1)
  ep = er * (d / (er @ n))[:, None]
  xy = np.stack(((ep - c0) @ r_ax, (ep - c0) @ u_ax), 1)
  A = np.c_[2 * xy, np.ones(len(xy))]
  sol = np.linalg.lstsq(A, (xy**2).sum(1), rcond=None)[0]
  a, b, R = sol[0], sol[1], float(np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0)))
  if not 0.02 < R < 0.15:
    return None
  centre = c0 + a * r_ax + b * u_ax
  round_err = float(np.std(np.hypot(xy[:, 0] - a, xy[:, 1] - b)) / R)

  def polar(img, angles, radii, lift=0.0):
    th = np.radians(angles)[:, None]
    p = centre + lift * n + (radii[None, :, None] * R) * (np.cos(th)[..., None] * r_ax + np.sin(th)[..., None] * u_ax)
    return _sample(img, p, intr)

  dark_img = rgb.min(axis=2).astype(float)  # black and red needles are both dark in the weakest channel
  face = float(np.percentile(polar(dark_img, np.arange(0, 360, 3.0), np.linspace(0.3, 0.6, 12)), 75))
  if face < 20:
    return None
  step = 0.5
  angles = np.arange(0, 360, step)
  in_scale = ((spec.start_deg + 6 - angles) % 360) <= spec.sweep_deg + 12
  # The needle stands a few mm above the face, which shifts it when seen at an angle. Take the height at which one
  # ray from the hub covers it best.
  best = (-1.0, None)
  for lift in NEEDLE_LIFTS:
    prof = polar(dark_img, angles, np.linspace(0.18, 0.60, 40), lift)
    sc = np.clip((face - prof) / face, 0, 1).mean(1)
    peak = float(np.where(in_scale, sc, -1.0).max())
    if peak > best[0]:
      best = (peak, sc)
  score = best[1]
  s = np.where(in_scale, score, -1.0)
  k = int(np.argmax(s))
  w = (k + np.arange(-8, 9)) % len(angles)  # sub-step angle: centroid of the peak
  wt = np.clip(score[w] - 0.5 * score[k], 0, None)
  theta = (angles[k] + step * float((np.arange(-8, 9) * wt).sum() / max(wt.sum(), 1e-9))) % 360
  away = np.minimum((angles - angles[k]) % 360, (angles[k] - angles) % 360) > 12
  margin = float(score[k] - score[away & in_scale].max())
  frac = ((spec.start_deg - theta) % 360)
  if frac > spec.sweep_deg + (360 - spec.sweep_deg) / 2:
    frac -= 360
  value = spec.vmin + frac / spec.sweep_deg * (spec.vmax - spec.vmin)
  lum = rgb.mean(axis=2)
  da, dr = np.arange(0, 360, 4.0), np.linspace(0.05, 0.9, 30)
  disc = polar(lum, da, dr)
  # where a reflection sits on the dial, in dial radii (right, up): the robot moves the camera towards that side
  wide_r = np.linspace(0.05, 1.3, 40)
  hot = polar(lum, da, wide_r) >= 250
  th = np.radians(da)
  off = (np.array([(np.cos(th)[:, None] * wide_r)[hot].mean(), (np.sin(th)[:, None] * wide_r)[hot].mean()])
         if hot.any() else np.zeros(2))
  # ticks: many dark / light changes around the scale ring distinguish a gauge from a plain white disc
  ring = polar(dark_img, np.arange(0, 360, 1.0), np.array([0.84, 0.86, 0.88, 0.90])).min(1)
  mark = ring < TICK_DARK * np.percentile(ring, 85)
  ticks = int((mark & ~np.roll(mark, 1)).sum())
  view = float(np.degrees(np.arccos(np.clip(-(n @ (centre / np.linalg.norm(centre))), -1, 1))))
  return {"value": float(value), "theta": float(theta), "centre": centre, "radius_m": R,
          "radius_px": float(fx * R / centre[2]), "view_deg": view, "needle": float(score[k]), "margin": margin,
          "glare": float((disc >= 250).mean()), "face": face, "round_err": round_err, "ticks": ticks, "glare_right": float(off[0]), "glare_up": float(off[1])}


def read_gauge(rgb: np.ndarray, depth: np.ndarray, intr, up: np.ndarray, spec: GaugeSpec, tries: int = 6):
  """Best dial in the frame, or None. ``rgb`` uint8 [H,W,3], ``depth`` metres [H,W], ``intr`` (fx, fy, cx, cy)."""
  lum = rgb.astype(np.float32).mean(axis=2)
  cands = sorted(_candidates(lum), key=lambda c: -c[0])
  seen, best = [], None
  for _, mask, big in cands:
    mid = np.array([(big[0].start + big[0].stop) / 2, (big[1].start + big[1].stop) / 2])
    if any(np.linalg.norm(mid - s) < 12 for s in seen):
      continue
    seen.append(mid)
    r = _read_candidate(mask, big, rgb, depth, intr, up, spec)
    if r is not None and r["ticks"] >= MIN_TICKS:
      q = r["needle"] + r["margin"] + min(r["ticks"], 30) / 60
      if best is None or q > best[0]:
        best = (q, r)
    if len(seen) >= tries:
      break
  return None if best is None else best[1]


@dataclass(frozen=True)
class Gates:
  """When a reading is trusted. Image quality only. Values are chosen on development scenes (NOTES step44)."""

  min_radius_px: float = 25.0
  max_view_deg: float = 55.0
  min_needle: float = 0.30
  min_margin: float = 0.12
  max_glare: float = 0.02
  max_round_err: float = 0.03


def accept(r: dict | None, g: Gates = Gates()) -> bool:
  return (r is not None and r["radius_px"] >= g.min_radius_px and r["view_deg"] <= g.max_view_deg
          and r["needle"] >= g.min_needle and r["margin"] >= g.min_margin and r["glare"] <= g.max_glare
          and r["round_err"] <= g.max_round_err)
