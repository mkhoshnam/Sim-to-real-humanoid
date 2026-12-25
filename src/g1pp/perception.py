"""Object perception from the head D435 (colour + depth) -> object position in the pelvis frame.

This file is the *only* way the policy learns where the cube and the plate are. The same code runs on the real
robot; the simulator only provides raw sensor images, never labels or object state:

  real robot:  D435 colour + depth (aligned, resized to 128x72) -> ``color_masks`` (HSV thresholds: red cube, blue
               plate) -> ``masked_centroid_optical`` -> ``optical_to_pelvis`` (camera extrinsic + FK of the
               *measured* waist joint angles) -> ``RGBDTracker`` (hold last estimate + age)
  simulation:  rendered colour + depth images -> ``SimPerceptionNoise`` (camera model: exposure, white balance,
               gamma, pixel noise, colour/depth misregistration, D435 depth noise, holes, edge dropout, flying
               pixels, IR shadow, lost frames) -> exactly the same functions. Latency and frame rate are modelled
               in ``SimRGBDStream``.

Nothing here reads object poses, segmentation labels or any other simulator state.

Conventions: the optical frame is the standard camera frame (x right, y down, z forward), depth is
planar z-depth in metres with 0 meaning "no return" (RealSense and mujoco_warp both use this).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

##
# Camera model.
##


@dataclass(frozen=True)
class Intrinsics:
  width: int
  height: int
  fx: float
  fy: float
  cx: float  # principal point, 0-based pixel index convention (pixel centres at integers)
  cy: float

  @staticmethod
  def from_fovy(width: int, height: int, fovy_deg: float) -> "Intrinsics":
    f = 0.5 * height / math.tan(0.5 * math.radians(fovy_deg))
    return Intrinsics(width, height, f, f, 0.5 * width - 0.5, 0.5 * height - 0.5)


# Head D435 mount from Unitree's g1_29dof_with_hand_rev_1_0.urdf (d435_joint, parent torso_link).
D435_POS_TORSO = (0.0576235, 0.01753, 0.42987)
D435_PITCH = 0.8307767239493009


def _rot_y(a: float) -> torch.Tensor:
  c, s = math.cos(a), math.sin(a)
  return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def torso_T_optical_nominal() -> tuple[torch.Tensor, torch.Tensor]:
  """Nominal rotation (3x3) and translation of the optical frame in torso_link (URDF values).

  URDF d435_link: x forward, y left, z up. Optical: x right (= -y_link), y down (= -z_link),
  z forward (= +x_link).
  """
  link_R_opt = torch.tensor([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
  return _rot_y(D435_PITCH) @ link_R_opt, torch.tensor(D435_POS_TORSO)


##
# Forward kinematics pelvis -> torso_link (G1 waist: yaw, then roll, then pitch).
# Joint origins from the G1 description: waist_yaw_link at pelvis origin, waist_roll_link at
# (-0.0039635, 0, 0.044) in waist_yaw_link, torso_link at the waist_roll_link origin.
##

_WAIST_ROLL_OFFSET = (-0.0039635, 0.0, 0.044)


def _axis_rot(axis: int, a: torch.Tensor) -> torch.Tensor:
  c, s = torch.cos(a), torch.sin(a)
  o, z = torch.ones_like(a), torch.zeros_like(a)
  if axis == 0:
    rows = [o, z, z, z, c, -s, z, s, c]
  elif axis == 1:
    rows = [c, z, s, z, o, z, -s, z, c]
  else:
    rows = [c, -s, z, s, c, z, z, z, o]
  return torch.stack(rows, dim=-1).reshape(*a.shape, 3, 3)


def pelvis_T_torso(waist_yaw: torch.Tensor, waist_roll: torch.Tensor, waist_pitch: torch.Tensor):
  """Batched FK from measured waist angles. Returns (R [B,3,3], p [B,3])."""
  r_yaw = _axis_rot(2, waist_yaw)
  p = r_yaw @ torch.tensor(_WAIST_ROLL_OFFSET, device=waist_yaw.device)
  r = r_yaw @ _axis_rot(0, waist_roll) @ _axis_rot(1, waist_pitch)
  return r, p


def optical_to_pelvis(pts_opt: torch.Tensor, waist_q: torch.Tensor, cam_R: torch.Tensor | None = None,
                      cam_p: torch.Tensor | None = None) -> torch.Tensor:
  """Points [B,3] in the optical frame -> pelvis frame, using FK of the measured waist angles.

  waist_q: [B,3] measured (yaw, roll, pitch). cam_R/cam_p: torso->optical extrinsic (defaults to
  the nominal URDF calibration; on the real robot pass your calibrated extrinsic).
  """
  if cam_R is None or cam_p is None:
    cam_R, cam_p = torso_T_optical_nominal()
  cam_R, cam_p = cam_R.to(pts_opt), cam_p.to(pts_opt)
  pts_torso = pts_opt @ cam_R.T + cam_p
  r, p = pelvis_T_torso(waist_q[:, 0], waist_q[:, 1], waist_q[:, 2])
  return (r @ pts_torso.unsqueeze(-1)).squeeze(-1) + p


##
# Masked depth -> 3D centroid.
##


def pixel_rays(k: Intrinsics, device) -> tuple[torch.Tensor, torch.Tensor]:
  """Per-pixel (x/z, y/z) in the optical frame, shapes [H,W]."""
  v, u = torch.meshgrid(torch.arange(k.height, device=device, dtype=torch.float32),
                        torch.arange(k.width, device=device, dtype=torch.float32), indexing="ij")
  return (u - k.cx) / k.fx, (v - k.cy) / k.fy


def masked_centroid_optical(depth: torch.Tensor, mask: torch.Tensor, rays: tuple[torch.Tensor, torch.Tensor],
                            min_pixels: int = 4, max_depth: float = 2.0, band: float = 0.05, iters: int = 3):
  """Robust 3D centroid of the masked pixels.

  depth [B,H,W] metres (0 = invalid), mask [B,H,W] bool.
  Iterated trimmed mean in depth: start from the mean depth of all masked pixels, then keep only
  pixels within +-``band`` of the current mean and repeat. This rejects the minority of mask pixels
  that bleed onto other surfaces (the table behind, the robot's own arm in front, flying pixels at
  edges) -- a step any real mask+depth pipeline needs -- at the cost of a few reductions.
  Returns (centroid [B,3], n_pixels [B], valid [B]).
  """
  rx, ry = rays
  ok = mask & (depth > 0.05) & (depth < max_depth)
  w = ok.float()
  zmean = (depth * w).sum(dim=(1, 2)) / w.sum(dim=(1, 2)).clamp(min=1.0)
  for _ in range(iters):
    w = (ok & ((depth - zmean[:, None, None]).abs() < band)).float()
    zmean = (depth * w).sum(dim=(1, 2)) / w.sum(dim=(1, 2)).clamp(min=1.0)
  n = w.sum(dim=(1, 2))
  zs = depth * w
  x = (rx * zs).sum(dim=(1, 2))
  y = (ry * zs).sum(dim=(1, 2))
  c = torch.stack([x, y, zs.sum(dim=(1, 2))], dim=-1) / n.clamp(min=1.0)[:, None]
  valid = n >= min_pixels
  return c, n, valid


##
# Object shape from the same colour mask and depth image (V20, opt-in). Plain geometry, no learned model, no labels:
# the second moments and the vertical extent of the visible object points, in the pelvis frame, with "up" taken
# from the IMU gravity estimate. The table height is not used.
##

SHAPE_BINS = 4  # horizontal slices of the visible object, bottom to top
# [cov xx, yy, zz, xy, xz, yz, height, pixel count] + per slice [centre x, centre y, width x, width y, share], valid, age_s
SHAPE_FEATS = 8 + 5 * SHAPE_BINS
SHAPE_DIM = SHAPE_FEATS + 2
SHAPE_MIN_PIXELS = 12


def optical_to_pelvis_rotation(waist_q: torch.Tensor, cam_R: torch.Tensor | None = None) -> torch.Tensor:
  """Rotation [B,3,3] taking optical-frame vectors to the pelvis frame (same chain as ``optical_to_pelvis``)."""
  if cam_R is None:
    cam_R = torso_T_optical_nominal()[0]
  r, _ = pelvis_T_torso(waist_q[:, 0], waist_q[:, 1], waist_q[:, 2])
  return r @ cam_R.to(waist_q)


def masked_shape(depth: torch.Tensor, mask: torch.Tensor, rays: tuple[torch.Tensor, torch.Tensor],
                 centroid_opt: torch.Tensor, waist_q: torch.Tensor, gravity: torch.Tensor,
                 cam_R: torch.Tensor | None = None, radius: float = 0.07, max_depth: float = 2.0):
  """Shape description of the masked object in one RGB-D frame.

  depth [B,H,W] m, mask [B,H,W] bool, centroid_opt [B,3] (from ``masked_centroid_optical``), waist_q [B,3] measured,
  gravity [B,3] unit vector in the pelvis frame (IMU estimate, pointing down).
  One camera sees only the near and upper surfaces, so no single axis or size is fitted: the visible points are
  summarised (second moments, vertical extent, and position and width of ``SHAPE_BINS`` horizontal slices) and the
  policy learns what they mean. Returns (features [B,SHAPE_FEATS], roughly unit scale; valid [B]).
  """
  rx, ry = rays
  pts = torch.stack((rx * depth, ry * depth, depth), dim=-1)  # [B,H,W,3] optical frame
  near = (pts - centroid_opt[:, None, None, :]).square().sum(-1) < radius * radius
  w = (mask & near & (depth > 0.05) & (depth < max_depth)).float()
  n = w.sum((1, 2))
  nc = n.clamp(min=1.0)
  mean = (pts * w[..., None]).sum((1, 2)) / nc[:, None]
  R = optical_to_pelvis_rotation(waist_q, cam_R)
  d = torch.einsum("bij,bhwj->bhwi", R, pts - mean[:, None, None, :]) * w[..., None]  # pelvis frame, about the mean
  cov = torch.einsum("bhwi,bhwj->bij", d, d) / nc[:, None, None]
  h = (d * -gravity[:, None, None, :]).sum(-1)  # height of each point above the mean (0 outside the mask)
  std = (h.square().sum((1, 2)) / nc).sqrt()
  keep = (w > 0) & (h.abs() <= 2.5 * std[:, None, None] + 1e-4)
  hi = torch.where(keep, h, torch.full_like(h, -1.0)).amax((1, 2))
  lo = torch.where(keep, h, torch.full_like(h, 1.0)).amin((1, 2))
  valid = n >= SHAPE_MIN_PIXELS
  height = torch.where(valid, hi - lo, 0.0)
  diag = torch.stack((cov[:, 0, 0], cov[:, 1, 1], cov[:, 2, 2]), dim=-1) / 0.015**2 - 0.7
  off = torch.stack((cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 2]), dim=-1) / 0.01**2
  parts = [diag, off, ((height - 0.05) / 0.02)[:, None], (n / 50.0 - 1.0)[:, None]]
  level = (h - lo[:, None, None]) / (hi - lo).clamp(min=1e-3)[:, None, None]  # 0 bottom .. 1 top
  slot = (level * SHAPE_BINS).long().clamp(0, SHAPE_BINS - 1)
  for k in range(SHAPE_BINS):
    wk = (keep & (slot == k)).float()
    nk = wk.sum((1, 2))
    c = (d[..., :2] * wk[..., None]).sum((1, 2)) / nk.clamp(min=1.0)[:, None]
    var = (((d[..., :2] - c[:, None, None, :]) * wk[..., None]).square()).sum((1, 2)) / nk.clamp(min=1.0)[:, None]
    share = nk / nc * SHAPE_BINS - 1.0
    parts += [c / 0.015, (var.sqrt() - 0.012) / 0.006, share[:, None]]
  feats = torch.cat(parts, dim=-1)
  return torch.where(valid[:, None], feats.clamp(-5.0, 5.0), 0.0), valid


class ShapeTracker:
  """Hold the shape features of the last accepted frame (robot and simulation). Output [B, SHAPE_DIM]."""

  def __init__(self, num_envs: int, device, dt: float, max_age: float = 2.0):
    self.dt, self.max_age = dt, max_age
    self.feats = torch.zeros(num_envs, SHAPE_FEATS, device=device)
    self.valid = torch.zeros(num_envs, dtype=torch.bool, device=device)
    self.age = torch.full((num_envs,), float(max_age), device=device)

  def reset(self, ids):
    self.feats[ids] = 0
    self.valid[ids] = False
    self.age[ids] = self.max_age

  def update(self, feats, detected, delivered):
    take = delivered & detected
    self.age = torch.where(take, 0.0, (self.age + self.dt).clamp(max=self.max_age))
    self.valid = torch.where(delivered, detected, self.valid)
    self.feats = torch.where(take[:, None], feats, self.feats)
    return torch.cat((self.feats, self.valid[:, None].float(), self.age[:, None]), dim=-1)


class SimShapeDelay:
  """Simulation only: deliver shape features with the same frame latency and losses as ``SimRGBDStream``."""

  def __init__(self, stream: "SimRGBDStream", tracker: ShapeTracker):
    self.stream, self.tracker = stream, tracker
    n, device = stream.ids.numel(), stream.ids.device
    size = len(stream.exists)
    self.feats = torch.zeros(size, n, SHAPE_FEATS, device=device)
    self.valid = torch.zeros(size, n, dtype=torch.bool, device=device)
    self.exists = torch.zeros(size, n, dtype=torch.bool, device=device)

  def reset(self, ids):
    self.exists[:, ids] = False
    self.tracker.reset(ids)

  def update(self, packet=None, frame_ok=None):
    """Call once per policy step, before ``stream.update`` advances its tick."""
    s = self.stream
    slot = s.tick % len(self.exists)
    if packet is None:
      self.exists[slot] = False
    else:
      self.feats[slot], self.valid[slot] = packet
      self.exists[slot] = frame_ok
    capture = s.tick - s.latency
    read = capture % len(self.exists)
    delivered = self.exists[read, s.ids] & (capture >= 0)
    return self.tracker.update(self.feats[read, s.ids], self.valid[read, s.ids], delivered)


##
# Colour segmentation (shared sim / real): HSV thresholds for the red cube and the blue plate.
##


@dataclass
class ColorSegCfg:
  red_hue: float = 25.0  # |hue| <= red_hue degrees (wraps around 0); table DR hue starts at 30 (no leak measured)
  blue_hue: tuple[float, float] = (185.0, 260.0)
  s_min: float = 0.3  # Isaac RTX renders the cube at s ~0.54 (MuJoCo ~0.78); a real camera is another renderer
  v_min: float = 0.12
  open_px: int = 1  # morphological opening radius (removes isolated pixels); 0 = off


def rgb_to_hsv(rgb: torch.Tensor):
  """rgb [...,3] in 0..255 (uint8 or float) -> hue degrees [0,360), saturation, value in [0,1]."""
  x = rgb.float() / 255.0
  r, g, b = x[..., 0], x[..., 1], x[..., 2]
  v, _ = x.max(-1)
  mn, _ = x.min(-1)
  d = v - mn
  s = torch.where(v > 0, d / v.clamp(min=1e-6), torch.zeros_like(v))
  dd = d.clamp(min=1e-6)
  h = torch.where(v == r, ((g - b) / dd) % 6.0, torch.where(v == g, (b - r) / dd + 2.0, (r - g) / dd + 4.0))
  h = torch.where(d > 0, h * 60.0, torch.zeros_like(h))
  return h, s, v


def _open(m: torch.Tensor, r: int) -> torch.Tensor:
  if r <= 0:
    return m
  k = 2 * r + 1
  x = m.float().unsqueeze(1)
  x = -torch.nn.functional.max_pool2d(-x, k, 1, r)  # erode
  x = torch.nn.functional.max_pool2d(x, k, 1, r)  # dilate
  return x.squeeze(1) > 0.5


def color_masks(rgb: torch.Tensor, cfg: ColorSegCfg | None = None) -> tuple[torch.Tensor, torch.Tensor]:
  """rgb [B,H,W,3] -> (cube mask, plate mask) [B,H,W] bool. The deployed robot runs this same function."""
  c = cfg or ColorSegCfg()
  h, s, v = rgb_to_hsv(rgb)
  sat = (s >= c.s_min) & (v >= c.v_min)
  red = sat & ((h <= c.red_hue) | (h >= 360.0 - c.red_hue))
  blue = sat & (h >= c.blue_hue[0]) & (h <= c.blue_hue[1])
  return _open(red, c.open_px), _open(blue, c.open_px)


##
# Simulation-only sensor model (applied to the rendered raw images before the shared code).
##


@dataclass
class SimPerceptionNoiseCfg:
  # depth (D435)
  depth_noise_a: float = 0.001  # sigma(z) = a + b z^2  [m]  (D435 at 0.4-0.8 m: ~1.5-3 mm)
  depth_noise_b: float = 0.0035
  depth_scale_err: float = 0.01  # per-episode multiplicative depth bias (+-1%)
  hole_prob_max: float = 0.08  # per-frame fraction of depth pixels dropped (sampled per episode)
  edge_jump: float = 0.03  # depth discontinuity [m] that counts as an edge
  edge_drop_prob_max: float = 0.5  # edge pixels returned as 0 (sampled per episode)
  edge_fly_prob_max: float = 0.3  # edge pixels returned as a foreground/background mix ("flying pixels")
  shadow_px: int = 2  # IR shadow: invalid band left of foreground edges, up to this many pixels
  # colour camera
  auto_exposure: bool = True  # gain = target / image mean (like the D435 colour stream's AE), renderer-independent
  exposure: tuple[float, float] = (0.35, 0.7)  # per-episode AE target mean brightness (0..1); a fixed gain if AE is off
  ae_gain: tuple[float, float] = (0.25, 4.0)  # AE gain limits
  white_balance: float = 0.06  # per-episode per-channel gain 1 +- this
  gamma: tuple[float, float] = (0.85, 1.2)
  desaturate_max: float = 0.35  # per-episode blend toward grey (glare, strong light, cheap sensor colour)
  pixel_noise_max: float = 8.0  # per-episode sigma of per-pixel noise, 0..255 units
  rgbd_shift_px: int = 1  # colour/depth misregistration, per episode, in pixels
  frame_drop_prob: float = 0.03  # whole frame lost (USB / driver)
  # v17 additions (default off = v13-v15 camera): slow auto-exposure, motion blur, low-frequency depth warp
  ae_lag_frames: tuple[float, float] = (0.0, 0.0)  # per-episode AE time constant in frames (0 = instant)
  motion_blur_max: float = 0.0  # per-episode blend with the previous raw frame (smear of anything that moves)
  depth_warp_max: float = 0.0  # per-episode amplitude of a smooth depth error field, m at 1 m (scales with z^2)
  depth_warp_cells: tuple[int, int] = (3, 5)  # resolution of that field (D435 "wavy plane" error)

  @staticmethod
  def off() -> "SimPerceptionNoiseCfg":
    """Ideal camera (ablations / clean evaluation)."""
    return SimPerceptionNoiseCfg(
      depth_noise_a=0.0, depth_noise_b=0.0, depth_scale_err=0.0, hole_prob_max=0.0, edge_drop_prob_max=0.0,
      edge_fly_prob_max=0.0, shadow_px=0, auto_exposure=False, exposure=(1.0, 1.0), white_balance=0.0, gamma=(1.0, 1.0), desaturate_max=0.0,
      pixel_noise_max=0.0, rgbd_shift_px=0, frame_drop_prob=0.0)


class SimPerceptionNoise:
  """Simulated camera imperfections on raw rendered images; per-episode parameters, ``reset(env_ids)`` at start."""

  def __init__(self, cfg: SimPerceptionNoiseCfg, num_envs: int, device):
    self.cfg = cfg
    self.n = num_envs
    self.device = device
    z = lambda *s: torch.zeros(*s, device=device)  # noqa: E731
    self.scale, self.hole_p, self.edge_drop, self.edge_fly = z(num_envs), z(num_envs), z(num_envs), z(num_envs)
    self.expo, self.gamma, self.pix_sigma, self.desat = z(num_envs), z(num_envs), z(num_envs), z(num_envs)
    self.wb = torch.ones(num_envs, 3, device=device)
    self.shift = torch.zeros(num_envs, 2, dtype=torch.long, device=device)
    self.ae_tau, self.gain_state, self.blur, self.warp_amp = z(num_envs), z(num_envs) - 1.0, z(num_envs), z(num_envs)
    self.warp = torch.zeros(num_envs, 1, *cfg.depth_warp_cells, device=device)
    self.prev_rgb: torch.Tensor | None = None  # last raw colour frame (uint8), for motion blur
    self.prev_ok = torch.zeros(num_envs, dtype=torch.bool, device=device)

  def reset(self, env_ids: torch.Tensor):
    k = len(env_ids)
    c = self.cfg
    u = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(k, *s, device=self.device)  # noqa: E731
    self.scale[env_ids] = 1.0 + u(-c.depth_scale_err, c.depth_scale_err)
    self.hole_p[env_ids] = u(0.0, c.hole_prob_max)
    self.edge_drop[env_ids] = u(0.0, c.edge_drop_prob_max)
    self.edge_fly[env_ids] = u(0.0, c.edge_fly_prob_max)
    self.expo[env_ids] = u(*c.exposure)
    self.wb[env_ids] = 1.0 + u(-c.white_balance, c.white_balance, 3)
    self.gamma[env_ids] = u(*c.gamma)
    self.pix_sigma[env_ids] = u(0.0, c.pixel_noise_max)
    self.desat[env_ids] = u(0.0, c.desaturate_max)
    self.shift[env_ids] = torch.randint(-c.rgbd_shift_px, c.rgbd_shift_px + 1, (k, 2), device=self.device)
    self.ae_tau[env_ids] = u(*c.ae_lag_frames)
    self.gain_state[env_ids] = -1.0  # first frame of the episode: AE starts converged
    self.blur[env_ids] = u(0.0, c.motion_blur_max)
    self.warp_amp[env_ids] = u(0.0, c.depth_warp_max)
    self.warp[env_ids] = torch.randn(k, 1, *c.depth_warp_cells, device=self.device)
    self.prev_ok[env_ids] = False

  def corrupt_depth(self, depth: torch.Tensor) -> torch.Tensor:
    c = self.cfg
    valid = depth > 0
    # D435 edges: invalid pixels, flying pixels (mix of foreground and background), IR shadow
    dpad = torch.where(valid, depth, torch.full_like(depth, 10.0)).unsqueeze(1)
    dmax = torch.nn.functional.max_pool2d(dpad, 3, 1, 1).squeeze(1)
    dmin = -torch.nn.functional.max_pool2d(-dpad, 3, 1, 1).squeeze(1)
    edge = valid & ((dmax - dmin) > c.edge_jump)
    r = torch.rand_like(depth)
    drop_e = edge & (r < self.edge_drop[:, None, None])
    fly_e = edge & ~drop_e & (r < (self.edge_drop + self.edge_fly)[:, None, None])
    mix = torch.rand_like(depth)
    d = torch.where(fly_e, mix * dmin + (1 - mix) * dmax.clamp(max=3.0), depth)
    # IR shadow: background pixels just left of a nearer surface (projector/imager baseline)
    shadow = torch.zeros_like(valid)
    for k in range(1, c.shadow_px + 1):
      nearer = torch.roll(depth, shifts=-k, dims=2) < depth - c.edge_jump
      nearer[..., -k:] = False
      shadow |= nearer & (torch.rand_like(depth) < 0.5)
    sigma = c.depth_noise_a + c.depth_noise_b * d.square()
    d = d * self.scale[:, None, None] + sigma * torch.randn_like(d)
    if c.depth_warp_max > 0.0:  # smooth, per-episode depth error field (plane fit residual of the real sensor)
      field = torch.nn.functional.interpolate(self.warp, size=d.shape[-2:], mode="bilinear", align_corners=True)[:, 0]
      d = d + self.warp_amp[:, None, None] * field * d.square()
    holes = torch.rand_like(depth) < self.hole_p[:, None, None]
    return torch.where(holes | drop_e | shadow | ~valid, torch.zeros_like(d), d)

  def corrupt_rgb(self, rgb: torch.Tensor) -> torch.Tensor:
    """Raw rendered colour [B,H,W,3] uint8 -> camera-like image (float 0..255)."""
    c = self.cfg
    x = rgb.float() / 255.0
    if c.motion_blur_max > 0.0:  # exposure smear: blend with the previous raw frame of the same episode
      if self.prev_rgb is None or self.prev_rgb.shape != rgb.shape:
        self.prev_rgb = rgb.to(torch.uint8).clone()
      b = (self.blur * self.prev_ok.float())[:, None, None, None]
      cur = x
      x = (1.0 - b) * x + b * (self.prev_rgb.float() / 255.0)
      self.prev_rgb = (cur * 255.0).round().to(torch.uint8)
      self.prev_ok[:] = True
    x = x * self.wb[:, None, None, :]
    if c.auto_exposure:  # meter on the whole frame, every frame
      gain = (self.expo / x.mean((1, 2, 3)).clamp(min=1e-3)).clamp(*c.ae_gain)
      if c.ae_lag_frames[1] > 0.0:  # the real AE converges over several frames (hand entering the view, light)
        g0 = torch.where(self.gain_state < 0.0, gain, self.gain_state)
        gain = g0 + (gain - g0) / self.ae_tau.clamp(min=1.0)
        self.gain_state = gain
    else:
      gain = self.expo
    x = x * gain[:, None, None, None]
    x = x + self.desat[:, None, None, None] * (x.mean(-1, keepdim=True) - x)
    x = x.clamp(0.0, 1.0).pow(self.gamma[:, None, None, None])
    x = x * 255.0 + self.pix_sigma[:, None, None, None] * torch.randn_like(x)
    # colour/depth misregistration: per-episode integer shift of the colour image
    out = torch.zeros_like(x)
    for dy in range(-c.rgbd_shift_px, c.rgbd_shift_px + 1):
      for dx in range(-c.rgbd_shift_px, c.rgbd_shift_px + 1):
        sel = ((self.shift[:, 0] == dy) & (self.shift[:, 1] == dx)).float()[:, None, None, None]
        out = out + sel * torch.roll(x, shifts=(dy, dx), dims=(1, 2))
    return out.clamp(0.0, 255.0)

  def frame_ok(self) -> torch.Tensor:
    """[B] bool: False when this frame is lost."""
    return torch.rand(self.n, device=self.device) >= self.cfg.frame_drop_prob


##
# Temporal model: camera frame rate, latency, hold-last-valid-estimate.
##


class EstimateTracker:
  """Hold an object's last accepted RGB-D detection, ticking once per policy step."""

  def __init__(self, num_envs: int, device, dt: float, max_age: float = 2.0, with_vel: bool = False,
               vel_alpha: float = 0.5, vel_max: float = 1.0, vel_max_gap: float = 0.25):
    self.dt, self.max_age = dt, max_age
    self.est = torch.zeros(num_envs, 3, device=device)
    self.valid = torch.zeros(num_envs, dtype=torch.bool, device=device)
    self.age = torch.full((num_envs,), float(max_age), device=device)
    self.with_vel, self.vel_alpha, self.vel_max, self.vel_max_gap = with_vel, vel_alpha, vel_max, vel_max_gap
    self.vel = torch.zeros_like(self.est)
    self.last_detection_s = torch.full((num_envs,), -torch.inf, dtype=torch.float64, device=device)

  def reset(self, ids):
    self.est[ids] = 0
    self.valid[ids] = False
    self.age[ids] = self.max_age
    self.vel[ids] = 0
    self.last_detection_s[ids] = -torch.inf

  def update(self, pos, detected, delivered, capture_s):
    take = delivered & detected
    self.age = torch.where(take, 0.0, (self.age + self.dt).clamp(max=self.max_age))
    self.valid = torch.where(delivered, detected, self.valid)
    if self.with_vel:
      gap = (capture_s - self.last_detection_s).to(pos)
      recent_pair = take & (gap > 0) & (gap <= self.vel_max_gap)
      slope = (pos - self.est) / torch.where(recent_pair, gap, 1.0)[:, None]
      v = self.vel.lerp(slope, self.vel_alpha)
      v *= (self.vel_max / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
      self.vel = torch.where(recent_pair[:, None], v, self.vel)
      self.vel = torch.where(((take & ~recent_pair) | (self.age > self.vel_max_gap))[:, None], 0.0, self.vel)
      self.last_detection_s = torch.where(take, capture_s, self.last_detection_s)
    self.est = torch.where(take[:, None], pos, self.est)
    return torch.cat((self.est, self.valid[:, None], self.age[:, None]), dim=-1)


class RGBDTracker:
  """Robot-side tick at the policy rate. Both estimates come from the same delivered RGB-D frame.

  Pass the camera's monotonic capture timestamp [B] in seconds (float64 or relative to stream start),
  and a boolean [B] indicating a delivery on this tick. Repeated and reordered frames are ignored.
  With no delivery the detection flags hold and age advances. Age is time since last acceptance,
  as trained in v13. Velocity uses the interval between exposures even if delivery jitters.
  """

  def __init__(self, num_envs, device, dt, max_age=2.0, cube_velocity=False, **vel_settings):
    self.cube = EstimateTracker(num_envs, device, dt, max_age, with_vel=cube_velocity, **vel_settings)
    self.plate = EstimateTracker(num_envs, device, dt, max_age)
    self.last_frame_s = torch.full((num_envs,), -torch.inf, dtype=torch.float64, device=device)

  def reset(self, ids):
    self.cube.reset(ids)
    self.plate.reset(ids)
    self.last_frame_s[ids] = -torch.inf

  def update(self, cube, plate, capture_s, delivered):
    fresh = delivered & torch.isfinite(capture_s) & (capture_s > self.last_frame_s)
    self.last_frame_s = torch.where(fresh, capture_s, self.last_frame_s)
    c = self.cube.update(*cube, fresh, capture_s)
    p = self.plate.update(*plate, fresh, capture_s)
    parts = (c, p, self.cube.vel) if self.cube.with_vel else (c, p)
    return torch.cat(parts, dim=-1)


class SimRGBDStream:
  """Delay captured RGB-D results as one packet before passing them to the shared robot tracker."""

  def __init__(self, tracker: RGBDTracker, frame_period: int, latency_range):
    self.tracker, self.frame_period = tracker, frame_period
    lo, hi = self.latency_range = tuple(latency_range)
    if frame_period < 1 or lo < 0 or hi < lo:
      raise ValueError("invalid RGB-D frame period or latency range")
    self.tick = 0
    n, device = tracker.last_frame_s.numel(), tracker.last_frame_s.device
    self.ids = torch.arange(n, device=device)
    self.latency = torch.full_like(self.ids, lo)
    shape = (hi + 1, n)
    self.pos = torch.zeros(*shape, 2, 3, device=device)
    self.valid = torch.zeros(*shape, 2, dtype=torch.bool, device=device)
    self.exists = torch.zeros(*shape, dtype=torch.bool, device=device)

  @property
  def capture_due(self):
    return self.tick % self.frame_period == 0

  def reset(self, ids):
    lo, hi = self.latency_range
    self.latency[ids] = torch.randint(lo, hi + 1, (len(ids),), device=self.ids.device)
    self.exists[:, ids] = False
    self.tracker.reset(ids)

  def update(self, estimates=None, frame_ok=None):
    slot = self.tick % len(self.exists)
    if estimates is None:
      self.exists[slot] = False
    else:
      (cube, cv), (plate, pv) = estimates
      self.pos[slot] = torch.stack((cube, plate), dim=1)
      self.valid[slot] = torch.stack((cv, pv), dim=1)
      self.exists[slot] = frame_ok
    capture_tick = self.tick - self.latency
    read = capture_tick % len(self.exists)
    pos = self.pos[read, self.ids]
    valid = self.valid[read, self.ids]
    delivered = self.exists[read, self.ids] & (capture_tick >= 0)
    self.tick += 1
    return self.tracker.update((pos[:, 0], valid[:, 0]), (pos[:, 1], valid[:, 1]),
                               capture_tick.double() * self.tracker.cube.dt, delivered)
