"""Step 32A: object shape features from the robot's own RGB-D pipeline (same in MuJoCo and Isaac).

Input is exactly what the robot has: the depth image, the robot's colour mask of the object (g1pp.perception.color_masks
on the camera RGB), the pixel rays of the nominal intrinsics and the measured waist encoders. Points are taken with the
same trimmed depth band as `masked_centroid_optical` and moved to the pelvis frame with the nominal extrinsic.
No simulator state is used. These features are recorded for an offline observability study (Step 32A); they are not an
input of any policy or controller.

Features (per env, F = 13):
  0 n        mask pixels kept after the depth band
  1-3 c      centroid (pelvis frame, m)
  4 z05, 5 z95   5th / 95th percentile of point height (pelvis z, m)
  6 s_maj, 7 s_min   std of the points along the major / minor horizontal axis (m)
  8 s_z      std of point height (m)
  9 elev     angle of the main 3D principal axis from the pelvis z axis (deg; 0 = vertical)
  10-12 l1..l3   3D covariance eigenvalues, descending (m^2)
"""
import math

import torch

from g1pp import perception as P

F = 13
NAMES = ["n", "cx", "cy", "cz", "z05", "z95", "s_maj", "s_min", "s_z", "elev", "l1", "l2", "l3"]


def shape_feats(depth, mask, rays, waist_q, band=0.05, iters=3, min_px=4, max_depth=2.0):
  B = depth.shape[0]
  rx, ry = rays
  ok = mask & (depth > 0.05) & (depth < max_depth)
  w = ok.float()
  zm = (depth * w).sum((1, 2)) / w.sum((1, 2)).clamp(min=1.0)
  for _ in range(iters):
    w = (ok & ((depth - zm[:, None, None]).abs() < band)).float()
    zm = (depth * w).sum((1, 2)) / w.sum((1, 2)).clamp(min=1.0)
  pts = torch.stack([rx * depth, ry * depth, depth], -1).reshape(B, -1, 3)  # optical frame
  w = w.reshape(B, -1)
  cam_R, cam_p = P.torso_T_optical_nominal()
  cam_R, cam_p = cam_R.to(pts), cam_p.to(pts)
  pt = pts @ cam_R.T + cam_p
  r, p = P.pelvis_T_torso(waist_q[:, 0], waist_q[:, 1], waist_q[:, 2])
  pp = torch.einsum("bij,bpj->bpi", r, pt) + p[:, None]
  n = w.sum(1)
  c = (pp * w[..., None]).sum(1) / n.clamp(min=1.0)[:, None]
  d = (pp - c[:, None]) * w[..., None]
  cov = d.transpose(1, 2) @ d / n.clamp(min=1.0)[:, None, None]
  ev, evec = torch.linalg.eigh(cov + 1e-12 * torch.eye(3, device=cov.device))  # ascending
  main = evec[..., 2]
  elev = torch.rad2deg(torch.acos(main[:, 2].abs().clamp(max=1.0)))
  cxy = cov[:, :2, :2]
  exy = torch.linalg.eigvalsh(cxy + 1e-12 * torch.eye(2, device=cov.device)).clamp(min=0)
  z = torch.where(w > 0, pp[..., 2], torch.full_like(pp[..., 2], math.nan))
  q = torch.nanquantile(z, torch.tensor([0.05, 0.95], device=z.device), dim=1)  # [2, B]
  out = torch.stack([n, c[:, 0], c[:, 1], c[:, 2], q[0], q[1], exy[:, 1].sqrt(), exy[:, 0].sqrt(),
                     cov[:, 2, 2].clamp(min=0).sqrt(), elev, ev[:, 2], ev[:, 1], ev[:, 0]], -1)
  bad = n < min_px
  out[bad, 1:] = math.nan
  return out
