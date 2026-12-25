"""Gauge reader, third version: ``gauge2.py`` (frozen with its step 45 test) with a settable minimum number of ticks.

Inputs as before: colour, aligned depth, camera intrinsics, "up" in the camera frame (IMU + waist encoders) and the
operator's ``GaugeSpec``. No training, no simulator labels, no poses.

Changes against ``gauge.py``:
  * dials are proposed from bright discs, dark discs and from depth (things that stick out of the panel);
  * both face polarities are read (dark needle on a light face, light needle on a dark face);
  * the dial is rectified on its depth plane and the centre and radius are taken from the tick marks, which a bright
    bezel or the side of the housing cannot shift;
  * the scale's end ticks correct a gauge that is mounted slightly rotated;
  * a reading is refused when the inner and outer halves of the needle give different angles (wrong centre).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from g1pp.gauge import GaugeSpec, camera_up  # noqa: F401  (same operator input and the same "up")

LEVELS = (30, 45, 60, 80, 100, 120, 140, 160, 180, 200, 215)
HEIGHTS = (0.008, 0.014)  # m above the panel plane, for depth proposals
NEEDLE_LIFTS = (0.0, 0.0015, 0.003, 0.0045, 0.006)
TICK_CLOSE = 11  # angular window of the tick filter, samples of 0.5 deg
TICK_ELONG = 1.3  # a tick is this much longer along the radius than it is wide
TICK_MIN = 5  # tick marks needed to call something a gauge and to place its centre


def _rays(yx, intr):
  fx, fy, cx, cy = intr
  return np.stack(((yx[:, 1] + 0.5 - cx) / fx, (yx[:, 0] + 0.5 - cy) / fy, np.ones(len(yx))), 1)


def _sample(img, pts, intr):
  fx, fy, cx, cy = intr
  u = fx * pts[..., 0] / pts[..., 2] + cx
  v = fy * pts[..., 1] / pts[..., 2] + cy
  return ndimage.map_coordinates(img, [v - 0.5, u - 0.5], order=1, mode="nearest")


def _plane(P3, iters=3, floor=0.003):
  """Robust plane through points: (unit normal towards the camera, point on it)."""
  keep = np.ones(len(P3), bool)
  n, c = None, None
  for _ in range(iters):
    c = P3[keep].mean(0)
    n = np.linalg.svd(P3[keep] - c, full_matrices=False)[2][2]
    res = (P3 - c) @ n
    keep = np.abs(res) < max(2.5 * np.median(np.abs(res)), floor)
    if keep.sum() < 20:
      break
  return (-n if n[2] > 0 else n), c


def _ellipses(lab_mask, min_px, origin=(0, 0), shape=(720, 1280)):
  """Elliptical connected regions of a boolean image: (mask, slice) in full-image coordinates."""
  H, W = shape
  lab, n = ndimage.label(lab_mask)
  if n == 0:
    return
  sizes = np.bincount(lab.ravel())
  for i, sl in enumerate(ndimage.find_objects(lab), start=1):
    h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
    if not (min_px <= sizes[i] and h >= 30 and w >= 30 and h < 0.9 * H and w < 0.9 * W):
      continue
    if sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == W:
      continue
    mask = ndimage.binary_fill_holes(lab[sl] == i)
    yx = np.argwhere(mask)
    ev = np.linalg.eigvalsh(np.cov(yx.T))
    if ev[0] <= 0:
      continue
    fill = len(yx) / (4 * np.pi * np.sqrt(ev[0] * ev[1]))
    if abs(fill - 1) > 0.08 or np.sqrt(ev[0] / ev[1]) < 0.35:
      continue
    yield mask, sl


def _proposals(lum, depth, intr, min_px=700):
  """Candidate dials from brightness (light or dark) and from depth, without duplicates."""
  found = []

  def add(mask, sl, score):
    ys, xs = np.nonzero(mask)
    mid = np.array([ys.mean() + sl[0].start, xs.mean() + sl[1].start])
    r = np.sqrt(len(ys) / np.pi)
    for f in found:
      if np.linalg.norm(mid - f[1]) < 0.25 * r and abs(r - f[2]) < 0.2 * r:
        return
    found.append((score, mid, r, mask, sl))

  # depth: the panel is the largest plane in view; a gauge housing sticks out of it
  step = 8
  yy, xx = np.mgrid[step // 2:lum.shape[0]:step, step // 2:lum.shape[1]:step]
  yx = np.stack((yy.ravel(), xx.ravel()), 1)
  z = depth[yx[:, 0], yx[:, 1]]
  good = (z > 0.1) & (z < 3.0)
  if good.sum() > 200:
    n, c = _plane(_rays(yx[good], intr) * z[good, None], iters=6, floor=0.006)
    fx, fy, cx, cy = intr
    u = (np.arange(lum.shape[1]) + 0.5 - cx) / fx
    v = (np.arange(lum.shape[0]) + 0.5 - cy) / fy
    height = (depth * (n[0] * u[None, :] + n[1] * v[:, None] + n[2])) - n @ c  # positive towards the camera
    valid = (depth > 0.1) & (depth < 3.0)
    for h in HEIGHTS:
      m = ndimage.binary_opening((height > h) & (height < 0.12) & valid, iterations=2)
      for mask, sl in _ellipses(m, min_px, shape=lum.shape):
        add(mask, sl, 2.0)
  for level in LEVELS:
    for m in (lum > level, lum < level):
      for mask, sl in _ellipses(m, min_px, shape=lum.shape):
        add(mask, sl, 1.0)
  found.sort(key=lambda f: -f[0])
  return found


def _ticks(Q, rho, angles, face):
  """Centre offset and ring radius from the tick marks, or None.

  Q: polar image (radius x angle) with ink low and the face high; rho its radii in units of the proposal radius R0.
  Ticks are dark marks narrow in angle and long in radius; arcs, rims and coloured zones are wide in angle and vanish
  in the difference to the angular closing. The outer ends of all ticks (long and short) lie on one circle.
  Returns (offset (right, up) / R0, ring radius / R0, tick angles in degrees about the new centre).
  """
  pad = np.concatenate((Q[:, -16:], Q, Q[:, :16]), 1)
  hat = (ndimage.grey_closing(pad, size=(1, TICK_CLOSE)) - pad)[:, 16:-16]
  # thin ticks are faint after blur: the threshold follows what the difference looks like between ticks (noise)
  marks = hat > max(3.0 * float(np.median(hat)) + 2.0, 0.035 * face, 5.0)
  lab, n = ndimage.label(np.concatenate((marks, marks[:, :24]), 1), structure=np.ones((3, 3)))
  if n < TICK_MIN:
    return None
  step = 360.0 / len(angles)
  dr = rho[1] - rho[0]
  pts = []
  for i, sl in enumerate(ndimage.find_objects(lab), start=1):
    h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
    if sl[1].start >= len(angles) or sl[1].start == 0:
      continue  # the wrapped copy (or its cut half) of a mark that is seen whole elsewhere
    if h * dr < 0.045 or w * step > 9.0 or sl[0].stop == len(rho):
      continue  # too short, too wide, or running out of the patch
    ys, xs = np.nonzero(lab[sl] == i)
    ang = np.radians(((xs.mean() + sl[1].start) * step) % 360)
    r_out = rho[sl[0].stop - 1]
    if h * dr < TICK_ELONG * np.radians(len(xs) / h * step) * r_out:
      continue  # not elongated along the radius
    pts.append((r_out * np.cos(ang), r_out * np.sin(ang)))
  if len(pts) < TICK_MIN:
    return None
  P = np.array(pts)
  rad = np.linalg.norm(P, axis=1)
  grid = np.arange(0.5, 1.2, 0.01)
  count = (np.abs(rad[None, :] - grid[:, None]) < 0.06).sum(1)
  if count.max() < TICK_MIN:
    return None
  ring = float(grid[np.argmax(count * grid**2)])  # the scale is the outermost well-populated circle
  x = np.zeros(2)
  for tol in (0.09, 0.06, 0.04, 0.03, 0.025):
    inl = np.abs(np.linalg.norm(P - x, axis=1) - ring) < tol
    if inl.sum() < TICK_MIN:
      return None
    Q_ = P[inl]
    A = np.c_[2 * Q_, np.ones(len(Q_))]
    sol = np.linalg.lstsq(A, (Q_**2).sum(1), rcond=None)[0]
    x = sol[:2]
    ring = float(np.sqrt(max(sol[2] + x @ x, 0)))
  inl = np.abs(np.linalg.norm(P - x, axis=1) - ring) < 0.035
  if inl.sum() < TICK_MIN or np.linalg.norm(x) > 0.25:
    return None
  d = P[inl] - x
  return x, ring, np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360


def _polar(img, centre, n, r_ax, u_ax, R, intr, angles, radii, lift=0.0):
  th = np.radians(angles)[:, None]
  p = centre + lift * n + (radii[None, :, None] * R) * (np.cos(th)[..., None] * r_ax + np.sin(th)[..., None] * u_ax)
  return _sample(img, p, intr)


def _read(mask, sl, rgb, depth, intr, up, spec, polarity):
  fx = intr[0]
  yx = np.argwhere(mask) + [sl[0].start, sl[1].start]
  # plane from the inner part of the region: the outline may include the side of the housing
  inner = np.argwhere(ndimage.binary_erosion(mask, iterations=max(int(0.12 * np.sqrt(mask.sum() / np.pi)), 1)))
  inner = inner + [sl[0].start, sl[1].start]
  if len(inner) < 150:
    return None
  z = depth[inner[:, 0], inner[:, 1]]
  good = (z > 0.1) & (z < 4.0)
  if good.sum() < 150:
    return None
  n, c0 = _plane(_rays(inner[good], intr) * z[good, None])
  d = n @ c0
  u_ax = up - (up @ n) * n
  if np.linalg.norm(u_ax) < 0.2:
    return None
  u_ax /= np.linalg.norm(u_ax)
  r_ax = np.cross(u_ax, n)
  edge = np.argwhere(mask & ~ndimage.binary_erosion(mask)) + [sl[0].start, sl[1].start]
  er = _rays(edge, intr)
  ep = er * (d / (er @ n))[:, None]
  xy = np.stack(((ep - c0) @ r_ax, (ep - c0) @ u_ax), 1)
  A = np.c_[2 * xy, np.ones(len(xy))]
  sol = np.linalg.lstsq(A, (xy**2).sum(1), rcond=None)[0]
  a, b = sol[0], sol[1]
  R0 = float(np.sqrt(max(sol[2] + a**2 + b**2, 0)))
  if not 0.025 < R0 < 0.17:
    return None
  centre = c0 + a * r_ax + b * u_ax
  round_err = float(np.std(np.hypot(xy[:, 0] - a, xy[:, 1] - b)) / R0)
  # the image in which ink and needle are dark and the face is bright
  dark_img = rgb.min(axis=2).astype(np.float32) if polarity > 0 else 255.0 - rgb.max(axis=2).astype(np.float32)

  t_angles = np.arange(0, 360, 0.5)
  rho = np.linspace(0.45, 1.22, 100)
  R, tick_angles, n_ticks = R0, None, 0
  for _ in range(2):  # second pass: about the corrected centre
    Q = _polar(dark_img, centre, n, r_ax, u_ax, R0, intr, t_angles, rho).T  # radius x angle
    face = float(np.percentile(Q[(rho > 0.45) & (rho < 0.62)], 75))
    if face < 20:
      return None
    t = _ticks(Q, rho, t_angles, face)
    if t is None:
      break
    off, ring, tick_angles = t
    centre = centre + R0 * (off[0] * r_ax + off[1] * u_ax)
    R = float(np.clip(ring / 0.93, 0.6, 1.12)) * R0
    n_ticks = len(tick_angles)
  step = 0.5
  angles = np.arange(0, 360, step)
  face = float(np.percentile(_polar(dark_img, centre, n, r_ax, u_ax, R, intr, np.arange(0, 360, 3.0),
                                    np.linspace(0.25, 0.6, 14)), 75))
  if face < 20:
    return None
  # how far the needle is seen to stick out from the hub in each direction, at the needle height that fits best
  radii = np.linspace(0.18, 0.62, 44)
  in_scale = ((spec.start_deg + 8 - angles) % 360) <= spec.sweep_deg + 16
  best = (-1.0, None, 0.0)
  for lift in NEEDLE_LIFTS:
    prof = _polar(dark_img, centre, n, r_ax, u_ax, R, intr, angles, radii, lift)
    dk = np.clip((face - prof) / face, 0, 1)
    peak = float(np.where(in_scale, dk.mean(1), -1.0).max())
    if peak > best[0]:
      best = (peak, dk, lift)
  dk = best[1]
  score = dk.mean(1)

  def peak_of(score):
    s = np.where(in_scale, score, -1.0)
    k = int(np.argmax(s))
    w = (k + np.arange(-10, 11)) % len(angles)
    wt = np.clip(score[w] - 0.5 * score[k], 0, None)
    return k, (angles[k] + step * float((np.arange(-10, 11) * wt).sum() / max(wt.sum(), 1e-9))) % 360

  k, theta = peak_of(score)
  half = len(radii) // 2
  _, th_in = peak_of(dk[:, :half].mean(1))
  _, th_out = peak_of(dk[:, half:].mean(1))
  split = float((th_out - th_in + 180) % 360 - 180)
  away = np.minimum((angles - angles[k]) % 360, (angles[k] - angles) % 360) > 12
  margin = float(score[k] - score[away & in_scale].max())
  # the scale's own end ticks: a gauge mounted slightly rotated, or a small error of "up"
  turn, ends = 0.0, False
  if tick_angles is not None:
    frac = (spec.start_deg - tick_angles + 40) % 360 - 40  # degrees clockwise from the nominal first tick
    frac = frac[(frac > -20) & (frac < spec.sweep_deg + 20)]
    if len(frac) >= 8:
      lo, hi = float(frac.min()), float(frac.max())
      if abs((hi - lo) - spec.sweep_deg) < 3.0 and abs(lo) < 12:
        turn, ends = -0.5 * (lo + hi - spec.sweep_deg), True  # counter-clockwise turn of the scale
  frac = (spec.start_deg + turn - theta) % 360
  if frac > spec.sweep_deg + (360 - spec.sweep_deg) / 2:
    frac -= 360
  value = spec.vmin + frac / spec.sweep_deg * (spec.vmax - spec.vmin)
  lum = rgb.mean(axis=2)
  disc = _polar(lum, centre, n, r_ax, u_ax, R, intr, np.arange(0, 360, 4.0), np.linspace(0.05, 0.92, 30))
  wide_a, wide_r = np.arange(0, 360, 4.0), np.linspace(0.05, 1.3, 40)
  hot = _polar(lum, centre, n, r_ax, u_ax, R, intr, wide_a, wide_r) >= 250
  th = np.radians(wide_a)
  offg = (np.array([(np.cos(th)[:, None] * wide_r)[hot].mean(), (np.sin(th)[:, None] * wide_r)[hot].mean()])
          if hot.any() else np.zeros(2))
  view = float(np.degrees(np.arccos(np.clip(-(n @ (centre / np.linalg.norm(centre))), -1, 1))))
  return {"value": float(value), "theta": float(theta), "centre": centre, "radius_m": float(R), "polarity": polarity,
          "radius_px": float(fx * R / centre[2]), "view_deg": view, "needle": float(score[k]), "margin": margin,
          "glare": float((disc >= 250).mean()), "face": face, "round_err": round_err, "ticks": n_ticks,
          "split_deg": split, "turn_deg": float(turn), "ends": ends, "lift": float(best[2]),
          "glare_right": float(offg[0]), "glare_up": float(offg[1])}


def read_gauge(rgb: np.ndarray, depth: np.ndarray, intr, up: np.ndarray, spec: GaugeSpec, tries: int = 8):
  """Best dial in the frame, or None. ``rgb`` uint8 [H,W,3], ``depth`` metres [H,W], ``intr`` (fx, fy, cx, cy)."""
  lum = rgb.astype(np.float32).mean(axis=2)
  best = None
  for _, _, _, mask, sl in _proposals(lum, depth, intr)[:tries]:
    inside = lum[sl][ndimage.binary_erosion(mask, iterations=4)]
    if len(inside) == 0:
      continue
    # most of a dial is face: its median tells light from dark
    med = float(np.median(inside))
    pols = (1,) if med > 130 else (-1,) if med < 60 else (1, -1)
    for pol in pols:
      r = _read(mask, sl, rgb, depth, intr, up, spec, pol)
      if r is None or r["ticks"] < TICK_MIN:
        continue
      q = r["needle"] + r["margin"] + min(r["ticks"], 30) / 30
      if best is None or q > best[0]:
        best = (q, r)
  return None if best is None else best[1]


@dataclass(frozen=True)
class Gates:
  """When a reading is trusted. Image quality only. Values are chosen on development scenes (NOTES step45)."""

  min_radius_px: float = 22.0
  max_view_deg: float = 65.0
  min_needle: float = 0.35
  min_margin: float = 0.12
  max_glare: float = 0.08
  max_split_deg: float = 2.0
  min_ticks: int = 0  # on top of TICK_MIN


def accept(r: dict | None, g: Gates = Gates()) -> bool:
  return (r is not None and r["radius_px"] >= g.min_radius_px and r["view_deg"] <= g.max_view_deg
          and r["needle"] >= g.min_needle and r["margin"] >= g.min_margin and r["glare"] <= g.max_glare
          and abs(r["split_deg"]) <= g.max_split_deg and r["ticks"] >= max(g.min_ticks, TICK_MIN))
