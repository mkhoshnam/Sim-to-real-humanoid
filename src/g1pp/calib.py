"""Head-camera (D435) extrinsic calibration from the robot's own sensors: shared sim / real code.

Why: the perception maps the cube from the optical frame to the torso with the camera mount. The nominal (URDF)
mount can be off by 1-2 cm / 1-2 deg on a real robot, which puts the hand beside the cube.

How (hand-eye, eye-to-hand on the same robot), using only what the real robot has:
  * a green marker (sticker / small ball) fixed on the right hand at MARKER_POS in MARKER_BODY;
  * the arm visits the poses in calib_poses.json slowly; at each pose the robot records its arm encoders and K frames
    at the camera's full resolution (calibration does not need the policy's 128x72);
  * camera: green colour threshold -> marker depth centroid -> marker centre in the optical frame;
  * kinematics: the robot model (MJCF, the same file as the URDF kinematics) and the measured arm angles give the marker
    in torso_link (``MarkerFK``; MuJoCo is used only as a kinematics library, like pinocchio);
  * least squares (Umeyama: rotation, translation and the depth scale) gives torso_T_optical; the residual tells
    whether the calibration is good.
Output: R (3x3), p (3) for ``perception.optical_to_pelvis(..., cam_R=R, cam_p=p)`` and depth_scale (depth * k),
saved as json on the robot.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from g1pp import perception as P

MARKER_BODY = "right_wrist_yaw_link"
MARKER_POS = (0.02, 0.0, 0.075)  # marker centre in MARKER_BODY [m]: on a short post on top of the wrist (most visible
#                                 spot in check_calibration.py screen; the post keeps the whole ball clear of the hand)
MARKER_RADIUS = 0.02  # [m] ball radius (a 4 cm ball, e.g. a painted ping-pong ball)


@dataclass
class GreenSegCfg:
  hue: tuple[float, float] = (85.0, 160.0)
  s_min: float = 0.45  # the marker is a strongly saturated green; yellow-green tables reach ~0.35
  v_min: float = 0.12
  open_px: int = 1


def green_mask(rgb: torch.Tensor, cfg: GreenSegCfg | None = None) -> torch.Tensor:
  """[B,H,W,3] colour image (0..255) -> [B,H,W] bool marker mask."""
  cfg = cfg or GreenSegCfg()
  h, s, v = P.rgb_to_hsv(rgb)
  m = (h >= cfg.hue[0]) & (h <= cfg.hue[1]) & (s >= cfg.s_min) & (v >= cfg.v_min)
  return P._open(m, cfg.open_px) if cfg.open_px > 0 else m


def predict_pixel(p_torso: torch.Tensor, k: P.Intrinsics, cam_R: torch.Tensor | None = None,
                  cam_p: torch.Tensor | None = None) -> torch.Tensor:
  """Where the marker should appear [B,2] (u, v) from its FK position in torso_link [B,3] and the (nominal) mount."""
  if cam_R is None or cam_p is None:
    cam_R, cam_p = P.torso_T_optical_nominal()
  cam_R, cam_p = cam_R.to(p_torso), cam_p.to(p_torso)
  q = (p_torso - cam_p) @ cam_R  # optical frame
  z = q[:, 2].clamp(min=1e-3)
  return torch.stack([k.fx * q[:, 0] / z + k.cx, k.fy * q[:, 1] / z + k.cy], -1)


def window_mask(shape, uv: torch.Tensor, radius_px: float) -> torch.Tensor:
  """[B,H,W] bool: pixels within radius_px of uv [B,2]."""
  b, h, w = shape
  v, u = torch.meshgrid(torch.arange(h, device=uv.device), torch.arange(w, device=uv.device), indexing="ij")
  return ((u[None] - uv[:, 0, None, None]) ** 2 + (v[None] - uv[:, 1, None, None]) ** 2) <= radius_px ** 2


def search_radius_px(k: P.Intrinsics, depth_m: float = 0.6, pos_err: float = 0.03, rot_err_deg: float = 3.0) -> float:
  """Search window for a mount error up to pos_err [m] and rot_err [deg] at a marker distance of depth_m."""
  import math

  return k.fx * (pos_err / depth_m + math.radians(rot_err_deg)) + 0.5 * k.fx * 2 * MARKER_RADIUS / depth_m


def marker_point_optical(depth: torch.Tensor, mask: torch.Tensor, rays, radius: float = MARKER_RADIUS,
                         min_pixels: int = 6):
  """Marker centre in the optical frame [B,3] and valid [B]: depth centroid of the visible surface, pushed back along
  the viewing ray by 2/3 of the ball radius (the mean depth of a ball's visible cap lies 2r/3 in front of its centre)."""
  c, _, valid = P.masked_centroid_optical(depth, mask, rays, min_pixels, band=0.03)
  n = c.norm(dim=-1, keepdim=True).clamp(min=1e-6)
  return c * (1 + (2.0 / 3.0) * radius / n), valid


class MarkerFK:
  """Marker position in torso_link from measured joint angles, with the robot's kinematic model."""

  def __init__(self, xml: str | Path | None = None, marker_body: str = MARKER_BODY, marker_pos=MARKER_POS):
    import mujoco
    from g1pp.robot import G1_DEX3_XML

    self._kinematics = mujoco.mj_kinematics
    self.m = mujoco.MjModel.from_xml_path(str(xml or G1_DEX3_XML))
    self.d = mujoco.MjData(self.m)
    self.bm = self.m.body(marker_body).id
    self.bt = self.m.body("torso_link").id
    self.off = np.asarray(marker_pos, dtype=np.float64)

  def __call__(self, joints: dict[str, float]) -> np.ndarray:
    self.d.qpos[:] = self.m.qpos0
    for n, q in joints.items():
      self.d.qpos[self.m.jnt_qposadr[self.m.joint(n).id]] = q
    self._kinematics(self.m, self.d)
    pw = self.d.xpos[self.bm] + self.d.xmat[self.bm].reshape(3, 3) @ self.off
    rt, pt = self.d.xmat[self.bt].reshape(3, 3), self.d.xpos[self.bt]
    return rt.T @ (pw - pt)


def kabsch(src: np.ndarray, dst: np.ndarray, with_scale: bool = False):
  """R, p, k minimising sum |R (k src_i) + p - dst_i|^2 (Umeyama): src = optical points, dst = torso points.

  k is the camera's depth scale correction (a D435 has ~1% depth scale error). Off by default: in the sim check the
  calibration poses span too little depth to estimate it (0.86% left of up to 1%); the policy is trained with the
  depth scale error instead. Returns R, p, k, residuals [N]."""
  cs, cd = src.mean(0), dst.mean(0)
  a, b = src - cs, dst - cd
  h = a.T @ b / len(src)
  u, sig, vt = np.linalg.svd(h)
  dfix = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
  r = vt.T @ dfix @ u.T
  k = float(np.trace(np.diag(sig) @ dfix) / (a ** 2).sum(1).mean()) if with_scale else 1.0
  p = cd - r @ (k * cs)
  res = np.linalg.norm((k * src) @ r.T + p - dst, axis=1)
  return r, p, k, res


def calibrate(pts_opt: np.ndarray, pts_torso: np.ndarray, max_residual: float = 0.01, min_points: int = 6,
              with_scale: bool = False):
  """Robust fit: Umeyama, drop points with residual > 3x median (and > max_residual), refit. Returns dict with R, p,
  depth_scale, rms residual, points used, ok flag."""
  keep = np.ones(len(pts_opt), dtype=bool)
  for _ in range(2):
    if keep.sum() < min_points:
      break
    r, p, k, _ = kabsch(pts_opt[keep], pts_torso[keep], with_scale)
    full = np.linalg.norm((k * pts_opt) @ r.T + p - pts_torso, axis=1)
    keep = full <= max(3 * np.median(full[keep]), max_residual)
  r, p, k, res = kabsch(pts_opt[keep], pts_torso[keep], with_scale)
  rms = float(np.sqrt((res ** 2).mean()))
  return {"R": r, "p": p, "depth_scale": k, "rms_residual_m": rms, "n_used": int(keep.sum()), "n_total": len(pts_opt),
          "ok": bool(keep.sum() >= min_points and rms < max_residual and abs(k - 1) < 0.05)}


def save(path: str | Path, cal: dict):
  Path(path).write_text(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cal.items()}, indent=2))


def load(path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
  """(R, p) for perception.optical_to_pelvis. The depth scale correction: ``load_depth_scale``."""
  c = json.loads(Path(path).read_text())
  return torch.tensor(c["R"], dtype=torch.float32), torch.tensor(c["p"], dtype=torch.float32)


def load_depth_scale(path: str | Path) -> float:
  """Multiply the D435 depth by this before perception."""
  return float(json.loads(Path(path).read_text()).get("depth_scale", 1.0))


def extrinsic_error(r_est: np.ndarray, p_est: np.ndarray, r_true: np.ndarray, p_true: np.ndarray):
  """(translation error [m], rotation error [deg])."""
  dr = r_est.T @ r_true
  ang = np.degrees(np.arccos(np.clip((np.trace(dr) - 1) / 2, -1, 1)))
  return float(np.linalg.norm(p_est - p_true)), float(ang)
