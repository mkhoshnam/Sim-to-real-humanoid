"""Push button from the head D435 (colour + depth): where the red cap is, which way the panel faces, lamp on or not.

The same code runs on the real robot and in training; the simulator only provides raw sensor images:

  colour + depth -> red threshold (the cap) -> depth centroid; plane fit of the panel points around it (facing);
  green pixels close above the button (the panel's lamp has switched on) -> pelvis frame by the nominal camera mount
  and FK of the *measured* waist angles.
"""

from __future__ import annotations

import torch

from g1pp import perception as P
from g1pp.switch_perception import _weighted_plane

PLATE_FEATS = 6  # centre (pelvis, m), outward normal (pelvis)
OUT_DIM = PLATE_FEATS + 2 + 1  # + valid, age_s, lamp seen green (latched)


def green_mask(rgb: torch.Tensor) -> torch.Tensor:
  r, g, b = rgb[..., 0].float(), rgb[..., 1].float(), rgb[..., 2].float()
  return (g > 90) & (g > 1.7 * r) & (g > 1.35 * b)


LAMP_UP, LAMP_BACK = 0.055, 0.025  # m: where the panel's lamp sits from the button's face (known panel layout)


def detect_button(rgb: torch.Tensor, depth: torch.Tensor, rays, waist_q: torch.Tensor, gravity: torch.Tensor,
                  min_cap: int = 20, min_lamp: int = 4, max_depth: float = 1.5,
                  cap_mask: torch.Tensor | None = None, lamp_mask: torch.Tensor | None = None):
  """One RGB-D frame; ``gravity`` [B,3] the IMU's estimate (pelvis frame, down). Returns (button [B,6] = centre, outward normal in the pelvis frame, ok [B], lamp_green [B]).
  ``cap_mask`` / ``lamp_mask`` [B,H,W] (step 63, the learned finder) replace the red and green colour rules; place and
  facing are still computed from the depth image and the IMU."""
  rx, ry = rays
  pts = torch.stack((rx * depth, ry * depth, depth), dim=-1)  # optical frame
  good = (depth > 0.1) & (depth < max_depth)
  red = (P.color_masks(rgb, P.ColorSegCfg(s_min=0.5))[0] if cap_mask is None else cap_mask) & good
  c, npx, ok = P.masked_centroid_optical(depth, red, rays, min_cap, max_depth=max_depth, band=0.05)
  dist2 = (pts - c[:, None, None, :]).square().sum(-1)
  ring = (good & ~red & (dist2 > 0.03**2) & (dist2 < 0.09**2)).float()  # the collar and panel around the cap
  mean, nrm = _weighted_plane(pts, ring)
  flat = ring * (((pts - mean[:, None, None, :]) * nrm[:, None, None, :]).sum(-1).abs() < 0.01)
  _, nrm = _weighted_plane(pts, flat)
  ok = ok & (flat.sum((1, 2)) >= 30)
  R = P.optical_to_pelvis_rotation(waist_q)
  up = torch.einsum("bij,bi->bj", R, -gravity)  # gravity-up in the optical frame
  up = up - (up * nrm).sum(-1, keepdim=True) * nrm
  up = up / up.norm(dim=-1, keepdim=True).clamp(min=1e-6)
  lamp_at = c + LAMP_UP * up - LAMP_BACK * nrm
  near_lamp = (pts - lamp_at[:, None, None, :]).square().sum(-1) < 0.03**2
  lit = green_mask(rgb) if lamp_mask is None else lamp_mask
  lamp = (lit & good & near_lamp).sum((1, 2)) >= min_lamp
  out = torch.cat((P.optical_to_pelvis(c, waist_q), torch.einsum("bij,bj->bi", R, nrm)), dim=-1)
  return torch.nan_to_num(out), ok, ok & lamp


class ButtonTracker:
  """Robot-side tick at the policy rate. Output [B, OUT_DIM]: button (6), valid, age_s, lamp (latched)."""

  def __init__(self, num_envs: int, device, dt: float, max_age: float = 2.0):
    self.dt, self.max_age = dt, max_age
    self.button = torch.zeros(num_envs, PLATE_FEATS, device=device)
    self.valid = torch.zeros(num_envs, dtype=torch.bool, device=device)
    self.lamp = torch.zeros(num_envs, dtype=torch.bool, device=device)
    self.age = torch.full((num_envs,), float(max_age), device=device)

  def reset(self, ids):
    self.button[ids] = 0
    self.valid[ids] = False
    self.lamp[ids] = False
    self.age[ids] = self.max_age

  def update(self, button, ok, lamp, delivered):
    take = delivered & ok
    self.age = torch.where(take, 0.0, (self.age + self.dt).clamp(max=self.max_age))
    self.valid = torch.where(delivered, ok, self.valid)
    self.button = torch.where(take[:, None], button, self.button)
    self.lamp |= delivered & lamp
    return torch.cat((self.button, self.valid[:, None].float(), self.age[:, None], self.lamp[:, None].float()), dim=-1)


class SimButtonStream:
  """Simulation only: a frame every ``frame_period`` policy steps, delivered ``latency`` steps later, some lost."""

  def __init__(self, tracker: ButtonTracker, frame_period: int, latency_range):
    self.tracker, self.frame_period, self.latency_range = tracker, frame_period, tuple(latency_range)
    n, device = tracker.button.shape[0], tracker.button.device
    self.ids = torch.arange(n, device=device)
    self.latency = torch.full_like(self.ids, self.latency_range[0])
    size = self.latency_range[1] + 1
    self.button = torch.zeros(size, n, PLATE_FEATS, device=device)
    self.ok = torch.zeros(size, n, 2, dtype=torch.bool, device=device)  # button seen, lamp green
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
      button, ok, lamp = detection
      self.button[slot] = button
      self.ok[slot] = torch.stack((ok, lamp), dim=-1)
      self.exists[slot] = frame_ok
    capture = self.tick - self.latency
    read = capture % size
    delivered = self.exists[read, self.ids] & (capture >= 0)
    ok = self.ok[read, self.ids]
    self.tick += 1
    return self.tracker.update(self.button[read, self.ids], ok[:, 0], ok[:, 1], delivered)
