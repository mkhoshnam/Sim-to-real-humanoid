"""Selector switch from the head D435 (colour + depth): where its plate is, which way it faces, how the lever stands.

The same code runs on the real robot and in training; the simulator only provides raw sensor images, never labels or
object state:

  colour + depth image -> yellow threshold (the switch plate) -> depth points -> plane fit (which way the plate faces)
  and centroid (where it is) -> dark pixels standing out of that plane (the lever) -> their long axis (the angle,
  relative to "up" from the IMU) -> pelvis frame by the nominal camera mount and FK of the *measured* waist angles.

``SwitchTracker`` holds the last accepted estimate and its age. ``SimSwitchStream`` (simulation only) adds the frame
rate and latency of the camera.
"""

from __future__ import annotations

import torch

from g1pp import perception as P

PLATE_R = 0.045  # m: the yellow switch plate
PROUD = 0.030  # m: how far the lever stands out of it
PLATE_FEATS = 6  # centre (pelvis, m), outward normal (pelvis)
LEVER_FEATS = 2  # sin 2a, cos 2a of the lever angle a (0 = horizontal, + = right-hand end up, as the robot sees it)
OUT_DIM = PLATE_FEATS + 2 + LEVER_FEATS + 2  # + (valid, age_s) for each of the two


def yellow_mask(rgb: torch.Tensor) -> torch.Tensor:
  """rgb [B,H,W,3] in 0..255 -> bool mask of the plate's colour."""
  r, g, b = rgb[..., 0].float(), rgb[..., 1].float(), rgb[..., 2].float()
  return (r > 60) & (20 * g > 11 * r) & (g < r) & (2 * b < g)


def _weighted_plane(pts: torch.Tensor, w: torch.Tensor):
  """Mean [B,3] and unit normal [B,3] (towards the camera) of the weighted points pts [B,H,W,3]."""
  n = w.sum((1, 2)).clamp(min=1.0)
  mean = (pts * w[..., None]).sum((1, 2)) / n[:, None]
  d = (pts - mean[:, None, None, :]) * w[..., None]
  cov = torch.einsum("bhwi,bhwj->bij", d, d) / n[:, None, None]
  cov = torch.nan_to_num(cov) + torch.diag(torch.tensor((3e-9, 2e-9, 1e-9), device=cov.device))
  _, vec = torch.linalg.eigh(cov)
  nrm = vec[..., 0]
  return mean, torch.where(((nrm * mean).sum(-1) > 0)[:, None], -nrm, nrm)


def detect_switch(rgb: torch.Tensor, depth: torch.Tensor, rays, waist_q: torch.Tensor, gravity: torch.Tensor,
                  min_plate: int = 30, min_lever: int = 8, max_depth: float = 1.5, open_px: int = 1,
                  plate_mask: torch.Tensor | None = None, lever_net=None, frame_only: bool = False):
  """One RGB-D frame. rgb [B,H,W,3] 0..255, depth [B,H,W] m, waist_q [B,3] measured, gravity [B,3] IMU estimate
  (pelvis frame, down). Returns (plate [B,6], plate_ok [B], lever [B,2], lever_ok [B]) in the pelvis frame.
  ``plate_mask`` [B,H,W]: the plate's pixels from the learned finder (``g1pp.finder``, step 57) instead of the colour
  rule; everything after that is the same. ``lever_net`` (``g1pp.lever_net``, step 63) reads the lever instead of the
  dark-pixel rule. ``frame_only`` (training of that network): returns (plate centre, normal, up, right, ok) in the
  camera frame."""
  rx, ry = rays
  pts = torch.stack((rx * depth, ry * depth, depth), dim=-1)  # optical frame
  good = (depth > 0.1) & (depth < max_depth)
  if plate_mask is None:
    mask = P._open(yellow_mask(rgb) & good, open_px) & good  # open_px 0 keeps a small, far plate
  else:
    mask = plate_mask & good
  c, npx, ok = P.masked_centroid_optical(depth, mask, rays, min_plate, max_depth=max_depth, band=0.05)
  near = (mask & ((pts - c[:, None, None, :]).square().sum(-1) < 0.06**2)).float()
  mean, nrm = _weighted_plane(pts, near)
  flat = near * (((pts - mean[:, None, None, :]) * nrm[:, None, None, :]).sum(-1).abs() < 0.006)
  mean, nrm = _weighted_plane(pts, flat)
  count = flat.sum((1, 2))
  ok = ok & (count >= min_plate)

  R = P.optical_to_pelvis_rotation(waist_q)  # [B,3,3]
  up = torch.einsum("bij,bi->bj", R, -gravity)  # gravity-up in the optical frame
  up = up - (up * nrm).sum(-1, keepdim=True) * nrm
  up = up / up.norm(dim=-1, keepdim=True).clamp(min=1e-6)
  right = torch.cross(up, nrm, dim=-1)  # as seen by someone facing the plate
  if frame_only:
    return mean, nrm, up, right, ok
  centre = P.optical_to_pelvis(mean, waist_q)
  normal = torch.einsum("bij,bj->bi", R, nrm)
  plate = torch.nan_to_num(torch.cat((centre, normal), dim=-1))
  if lever_net is not None:
    feat, readable = lever_net.read(rgb, depth, rays, mean, nrm, up, right)
    return plate, ok, feat, ok & readable

  # the lever: dark, not yellow, standing out of the plate within its radius
  d = pts - mean[:, None, None, :]
  out = (d * nrm[:, None, None, :]).sum(-1)
  u = (d * right[:, None, None, :]).sum(-1)
  v = (d * up[:, None, None, :]).sum(-1)
  bright = rgb.float().amax(-1)
  ref = (bright * flat).sum((1, 2)) / count.clamp(min=1.0)  # how bright the plate looks in this frame
  lever = (good & ~yellow_mask(rgb) & (bright < 0.5 * ref[:, None, None]) & (out > 0.012) & (out < PROUD + 0.015)
           & (u * u + v * v < 0.042**2)).float()
  nl = lever.sum((1, 2))
  nc = nl.clamp(min=1.0)
  mu, mv = (u * lever).sum((1, 2)) / nc, (v * lever).sum((1, 2)) / nc
  du, dv = (u - mu[:, None, None]) * lever, (v - mv[:, None, None]) * lever
  cuu, cvv, cuv = (du * du).sum((1, 2)) / nc, (dv * dv).sum((1, 2)) / nc, (du * dv).sum((1, 2)) / nc
  diff, cross = cuu - cvv, 2.0 * cuv
  spread = (diff * diff + cross * cross).sqrt()
  total = cuu + cvv
  long_enough = (total + spread) > 3.0 * (total - spread)  # not a long thing: hidden, or something else
  lever_ok = ok & (nl >= min_lever) & long_enough & (spread > 1e-9)
  angle2 = torch.atan2(cross, diff)  # 2a
  feat = torch.stack((torch.sin(angle2), torch.cos(angle2)), dim=-1)
  return plate, ok, torch.nan_to_num(feat), lever_ok


class SwitchTracker:
  """Robot-side tick at the policy rate. Output [B, OUT_DIM]: plate (6), valid, age_s, lever (2), valid, age_s."""

  def __init__(self, num_envs: int, device, dt: float, max_age: float = 2.0):
    self.dt, self.max_age = dt, max_age
    self.plate = torch.zeros(num_envs, PLATE_FEATS, device=device)
    self.lever = torch.zeros(num_envs, LEVER_FEATS, device=device)
    self.valid = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
    self.age = torch.full((num_envs, 2), float(max_age), device=device)

  def reset(self, ids):
    self.plate[ids] = 0
    self.lever[ids] = 0
    self.valid[ids] = False
    self.age[ids] = self.max_age

  def update(self, plate, plate_ok, lever, lever_ok, delivered):
    detected = torch.stack((plate_ok, lever_ok), dim=-1)
    take = delivered[:, None] & detected
    self.age = torch.where(take, 0.0, (self.age + self.dt).clamp(max=self.max_age))
    self.valid = torch.where(delivered[:, None], detected, self.valid)
    self.plate = torch.where(take[:, :1], plate, self.plate)
    self.lever = torch.where(take[:, 1:], lever, self.lever)
    v = self.valid.float()
    return torch.cat((self.plate, v[:, :1], self.age[:, :1], self.lever, v[:, 1:], self.age[:, 1:]), dim=-1)


def render_only_when_due(env, stream) -> None:
  """Simulation speed only: skip rendering on steps whose picture nothing reads (the robot's code uses every
  ``frame_period``-th one). Streams register here; the wrapped ``sense`` renders when any of them is due."""
  streams = getattr(env, "_g1pp_streams", None)
  if streams is None:
    streams = env._g1pp_streams = []
    sense = env.sim.sense

    def sense_when_due():
      if any(x.capture_due for x in streams):
        sense()

    env.sim.sense = sense_when_due
  streams.append(stream)


class SimSwitchStream:
  """Simulation only: a frame every ``frame_period`` policy steps, delivered ``latency`` steps later, some lost."""

  def __init__(self, tracker: SwitchTracker, frame_period: int, latency_range):
    self.tracker, self.frame_period, self.latency_range = tracker, frame_period, tuple(latency_range)
    n, device = tracker.plate.shape[0], tracker.plate.device
    self.ids = torch.arange(n, device=device)
    self.latency = torch.full_like(self.ids, self.latency_range[0])
    size = self.latency_range[1] + 1
    self.plate = torch.zeros(size, n, PLATE_FEATS, device=device)
    self.lever = torch.zeros(size, n, LEVER_FEATS, device=device)
    self.ok = torch.zeros(size, n, 2, dtype=torch.bool, device=device)
    self.exists = torch.zeros(size, n, dtype=torch.bool, device=device)
    self.tick = 0

  @property
  def capture_due(self):
    return self.tick % self.frame_period == 0

  def reset(self, ids):
    lo, hi = self.latency_range
    self.latency[ids] = torch.randint(lo, hi + 1, (len(ids),), device=self.ids.device)
    self.exists[:, ids] = False
    self.tracker.reset(ids)

  def update(self, detection=None, frame_ok=None):
    size = len(self.exists)
    slot = self.tick % size
    if detection is None:
      self.exists[slot] = False
    else:
      plate, plate_ok, lever, lever_ok = detection
      self.plate[slot], self.lever[slot] = plate, lever
      self.ok[slot] = torch.stack((plate_ok, lever_ok), dim=-1)
      self.exists[slot] = frame_ok
    capture = self.tick - self.latency
    read = capture % size
    delivered = self.exists[read, self.ids] & (capture >= 0)
    ok = self.ok[read, self.ids]
    self.tick += 1
    return self.tracker.update(self.plate[read, self.ids], ok[:, 0], self.lever[read, self.ids], ok[:, 1], delivered)
