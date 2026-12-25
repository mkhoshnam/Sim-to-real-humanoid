"""Robot side, step 63: the switch lever's angle, read by a network (instead of the dark-pixel rule).

The plate's place and facing come from depth as before (``switch_perception``). The network sees two 48x48 views, both
with "up" from the IMU at the top:
  - straightened: points of a 10 cm square lying on the plate (slightly in front of it, where the lever is); per point
    the camera's colour and how far the surface seen there stands out of the plate;
  - as the camera sees it: the picture around the plate's centre, colour and depth. It does not depend on the plate's
    facing, which is badly estimated when only a narrow strip of the plate shows.
It answers the lever angle (as sin 2a, cos 2a). The length of that answer says how sure it is; the robot takes it only
above a line that was chosen on separate pictures and is stored with the weights.

Trained on rendered pictures; the training answers are the true lever angles of those scenes (approved by the user on
25 Dec). Nothing from the simulator is used when it runs.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

WEIGHTS = Path(__file__).resolve().parents[2] / "output" / "lever" / "lever.pt"
SIZE, HALF, OFFSET = 48, 0.05, 0.012  # points per side, half width (m), distance in front of the plate (m)


def crop(rgb: torch.Tensor, depth: torch.Tensor, rays, mean: torch.Tensor, nrm: torch.Tensor, up: torch.Tensor,
         right: torch.Tensor) -> torch.Tensor:
  """rgb [B,H,W,3] 0..255, depth [B,H,W] m, the plate's centre / normal / up / right [B,3] in the camera frame
  -> [B,10,SIZE,SIZE] (straightened: colour, height above the plate, valid; camera's view: colour, depth, valid)."""
  rx, ry = rays
  H, W = depth.shape[-2:]
  fx, fy = 1.0 / (rx[0, 1] - rx[0, 0]), 1.0 / (ry[1, 0] - ry[0, 0])
  cx, cy = -rx[0, 0] * fx, -ry[0, 0] * fy
  s = torch.linspace(-HALF, HALF, SIZE, device=depth.device)
  v, u = torch.meshgrid(-s, s, indexing="ij")  # top row = up
  pts = ((mean + OFFSET * nrm)[:, None, None, :] + u[None, :, :, None] * right[:, None, None, :]
         + v[None, :, :, None] * up[:, None, None, :])
  z = pts[..., 2].clamp(min=0.05)
  px, py = pts[..., 0] / z * fx + cx, pts[..., 1] / z * fy + cy
  grid = torch.stack((2 * px / (W - 1) - 1, 2 * py / (H - 1) - 1), dim=-1)
  colour = F.grid_sample(rgb.float().permute(0, 3, 1, 2), grid, align_corners=True) / 255.0 - 0.5
  seen_depth = F.grid_sample(depth[:, None], grid, mode="nearest", align_corners=True)[:, 0]
  near = F.grid_sample(torch.stack((rx * depth, ry * depth), dim=1), grid, mode="nearest", align_corners=True)
  seen = torch.stack((near[:, 0], near[:, 1], seen_depth), dim=-1)  # the surface actually seen there
  out = ((seen - mean[:, None, None, :]) * nrm[:, None, None, :]).sum(-1)
  valid = (seen_depth > 0.1) & (out.abs() < 0.08)
  height = torch.where(valid, out.clamp(-0.03, 0.06) / 0.03, torch.zeros_like(out))
  straight = torch.cat((colour, height[:, None], valid[:, None].float()), dim=1)

  # the camera's view: a square around the centre's pixel, turned so that the IMU's "up" points up
  def pixel(p):
    d = p[:, 2].clamp(min=0.05)
    return torch.stack((p[:, 0] / d * fx + cx, p[:, 1] / d * fy + cy), dim=-1)

  centre = pixel(mean)
  up_px = F.normalize(pixel(mean + 0.02 * up) - centre, dim=-1)
  right_px = torch.stack((-up_px[:, 1], up_px[:, 0]), dim=-1)  # image rows run downwards
  dist = mean[:, 2].clamp(min=0.1)
  half = 1.2 * HALF * fx / dist  # pixels
  at = centre[:, None, None, :] + half[:, None, None, None] * (u[None, :, :, None] / HALF * right_px[:, None, None, :]
                                                               + v[None, :, :, None] / HALF * up_px[:, None, None, :])
  grid = torch.stack((2 * at[..., 0] / (W - 1) - 1, 2 * at[..., 1] / (H - 1) - 1), dim=-1)
  colour = F.grid_sample(rgb.float().permute(0, 3, 1, 2), grid, align_corners=True) / 255.0 - 0.5
  seen_depth = F.grid_sample(depth[:, None], grid, mode="nearest", align_corners=True)[:, 0]
  off = seen_depth - dist[:, None, None]
  valid = (seen_depth > 0.1) & (off.abs() < 0.12)
  near = torch.where(valid, off.clamp(-0.06, 0.06) / 0.03, torch.zeros_like(off))
  return torch.nan_to_num(torch.cat((straight, colour, near[:, None], valid[:, None].float()), dim=1))


class Net(nn.Module):
  def __init__(self):
    super().__init__()
    layers, c = [], 10
    for o in (32, 64, 96, 128):
      layers += [nn.Conv2d(c, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU(), nn.MaxPool2d(2)]
      c = o
    self.body = nn.Sequential(*layers)
    self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 3 * 3, 128), nn.SiLU(), nn.Linear(128, 2))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """[B,2]: (sin 2a, cos 2a) as a direction; its length is how sure the network is."""
    return self.head(self.body(x))


class LeverNet:
  def __init__(self, path: str | Path = WEIGHTS, device="cpu"):
    self.net = Net().to(device)
    saved = torch.load(path, map_location=device, weights_only=True)
    self.net.load_state_dict(saved["net"])
    self.line = float(saved["line"])
    self.net.eval()

  @torch.inference_mode()
  def read(self, rgb, depth, rays, mean, nrm, up, right) -> tuple[torch.Tensor, torch.Tensor]:
    """([B,2] sin 2a / cos 2a, [B] readable)."""
    out = self.net(crop(rgb, depth, rays, mean, nrm, up, right))
    return torch.nan_to_num(F.normalize(out, dim=-1)), out.norm(dim=-1) > self.line
