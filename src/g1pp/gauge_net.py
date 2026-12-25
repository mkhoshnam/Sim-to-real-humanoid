"""Gauge reader with a learned needle reading (same interface as ``gauge3``, so the same evaluation scripts run it).

  camera frame -> dial found and placed by ``gauge3`` (colour, depth, "up" from IMU + waist encoders; no simulator
  data) -> the dial flattened to a small square picture, upright -> network -> where the needle stands between the two
  ends of the scale (+ how sure it is) -> value through the operator's ``GaugeSpec``.

The network was trained on rendered pictures whose answer (the gauge's value) came from the simulator; that is a
training label only. At run time it sees pixels and the operator's scale angles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from g1pp import gauge3 as G3
from g1pp.gauge3 import GaugeSpec, camera_up  # noqa: F401  (same operator input and the same "up")

SIZE = 128  # pixels of the flattened dial
SPAN = 1.25  # half width of the picture in dial radii
BINS = 220  # positions of the needle: fractions of the scale from LO to HI
LO, HI = -0.05, 1.05
WEIGHTS = Path(__file__).resolve().parents[2] / "output/inspect/gauge_net/net.pt"


def bin_centres() -> torch.Tensor:
  return LO + (torch.arange(BINS) + 0.5) * (HI - LO) / BINS


def spec_features(start_deg, sweep_deg) -> torch.Tensor:
  """[B, 3] what the operator knows about the scale: where it starts and how far it goes."""
  a = torch.as_tensor(start_deg, dtype=torch.float32) * math.pi / 180
  return torch.stack((torch.sin(a), torch.cos(a), torch.as_tensor(sweep_deg, dtype=torch.float32) / 360), dim=-1)


class NeedleNet(nn.Module):
  def __init__(self):
    super().__init__()
    layers, c = [], 5  # colour + the two picture coordinates (the answer is an angle about the middle)
    for out in (32, 64, 128, 192, 256):
      layers += [nn.Conv2d(c, out, 3, 2, 1, bias=False), nn.BatchNorm2d(out), nn.SiLU(),
                 nn.Conv2d(out, out, 3, 1, 1, bias=False), nn.BatchNorm2d(out), nn.SiLU()]
      c = out
    self.body = nn.Sequential(*layers)
    self.head = nn.Sequential(nn.Flatten(), nn.Linear(256 * 4 * 4, 512), nn.SiLU(), nn.Dropout(0.1))
    self.out = nn.Linear(512 + 3, BINS)
    g = torch.linspace(-1, 1, SIZE)
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    self.register_buffer("coords", torch.stack((xx, yy))[None], persistent=False)

  def forward(self, img: torch.Tensor, spec: torch.Tensor) -> torch.Tensor:
    """img [B,3,SIZE,SIZE] in 0..1, spec [B,3] -> logits over the needle positions."""
    x = (img - img.mean((1, 2, 3), keepdim=True)) / img.std((1, 2, 3), keepdim=True).clamp(min=0.02)
    x = torch.cat((x, self.coords.expand(len(x), -1, -1, -1)), dim=1)
    return self.out(torch.cat((self.head(self.body(x)), spec), dim=-1))


def decode(logits: torch.Tensor):
  """(fraction [B], confidence [B]): mean of the peak and how much probability sits within 2 % of the scale of it."""
  p = logits.softmax(-1)
  c = bin_centres().to(p.device)
  peak = p.argmax(-1)
  near = (c[None] - c[peak][:, None]).abs() <= 0.02
  mass = (p * near).sum(-1)
  return (p * near * c[None]).sum(-1) / mass.clamp(min=1e-9), mass


def dial_crop(rgb: np.ndarray, depth: np.ndarray, intr, up: np.ndarray, centre: np.ndarray, radius: float):
  """The dial seen head on and upright, uint8 [SIZE,SIZE,3], or None. ``centre`` (optical frame), ``radius`` (m)."""
  fx, fy, cx, cy = intr
  u0, v0 = fx * centre[0] / centre[2] + cx, fy * centre[1] / centre[2] + cy
  rad = 0.85 * fx * radius / centre[2]
  h, w = depth.shape
  y0, y1 = max(int(v0 - rad), 0), min(int(v0 + rad) + 1, h)
  x0, x1 = max(int(u0 - rad), 0), min(int(u0 + rad) + 1, w)
  if y1 - y0 < 8 or x1 - x0 < 8:
    return None
  yy, xx = np.mgrid[y0:y1, x0:x1]
  inside = (yy + 0.5 - v0) ** 2 + (xx + 0.5 - u0) ** 2 <= rad**2
  yx = np.stack((yy[inside], xx[inside]), 1)
  z = depth[yx[:, 0], yx[:, 1]]
  good = (z > 0.1) & (z < 4.0)
  if good.sum() < 100:
    return None
  n, _ = G3._plane(G3._rays(yx[good], intr) * z[good, None])
  u_ax = up - (up @ n) * n
  u_ax /= max(np.linalg.norm(u_ax), 1e-9)
  r_ax = np.cross(u_ax, n)
  s = (np.arange(SIZE) + 0.5) / SIZE * 2 - 1
  pts = centre + SPAN * radius * (s[None, :, None] * r_ax + (-s)[:, None, None] * u_ax)
  img = np.stack([G3._sample(rgb[..., k].astype(np.float32), pts, intr) for k in range(3)], -1)
  return img.clip(0, 255).astype(np.uint8)


_NET: dict = {}


def _net() -> NeedleNet:
  if "net" not in _NET:
    ck = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    net = NeedleNet()
    net.load_state_dict(ck["model"])
    net.eval()
    _NET["net"], _NET["min_conf"] = net, ck.get("min_conf", 0.9)
  return _NET["net"]


def read_gauge(rgb: np.ndarray, depth: np.ndarray, intr, up: np.ndarray, spec: GaugeSpec, tries: int = 8):
  """Best dial in the frame, or None. Same arguments and keys as ``gauge3.read_gauge``."""
  r = G3.read_gauge(rgb, depth, intr, up, spec, tries)
  if r is None:
    return None
  crop = dial_crop(rgb, depth, intr, up, r["centre"], r["radius_m"])
  if crop is None:
    return None
  net = _net()
  with torch.no_grad():
    img = torch.from_numpy(crop).permute(2, 0, 1)[None].float() / 255
    frac, conf = decode(net(img, spec_features([spec.start_deg], [spec.sweep_deg])))
  r["value_geometry"] = r["value"]
  r["value"] = float(spec.vmin + float(frac[0]) * (spec.vmax - spec.vmin))
  r["conf"] = float(conf[0])
  return r


@dataclass(frozen=True)
class Gates:
  min_radius_px: float = 22.0
  max_view_deg: float = 65.0
  min_conf: float | None = None  # None = the value stored with the weights (chosen on development scenes)


def accept(r: dict | None, g: Gates = Gates()) -> bool:
  if r is None:
    return False
  _net()
  need = _NET["min_conf"] if g.min_conf is None else g.min_conf
  return r["radius_px"] >= g.min_radius_px and r["view_deg"] <= g.max_view_deg and r["conf"] >= need
