"""Learned seeing (step 57): where the switch plate and the dial face are in a colour + depth picture.

Robot code: the same file runs on the real robot and in the simulator. Input: the camera's colour and depth images.
Output: per pixel, the probability of "switch plate" and of "dial face". It replaces only the colour / shape rules that
picked the pixels; distance, facing and angles are still computed from the depth image and the IMU as before.

Trained on rendered pictures; the training answers come from the true positions in those scenes (approved by the user on
25 Dec). Nothing from the simulator is used when it runs.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

CLASSES = ("plate", "dial")
WEIGHTS = Path(__file__).resolve().parents[2] / "output/finder/finder.pt"
# step 63: the same network trained on the push button; its two outputs are "red cap" and "lit lamp"
BUTTON_WEIGHTS = Path(__file__).resolve().parents[2] / "output/button/button.pt"
MAX_DEPTH = 4.0


def features(rgb: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
  """rgb [B,H,W,3] 0..255, depth [B,H,W] m (0 = no reading) -> network input [B,5,H,W]."""
  c = rgb.float().permute(0, 3, 1, 2) / 255.0 - 0.5
  valid = ((depth > 0.1) & (depth < MAX_DEPTH)).float()
  d = depth.clamp(0.0, MAX_DEPTH) * valid / MAX_DEPTH
  return torch.cat((c, d[:, None], valid[:, None]), dim=1)


def _block(i: int, o: int) -> nn.Sequential:
  return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU(),
                       nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU())


class Net(nn.Module):
  """A small U-shaped network (about 0.7 million parameters), any image size."""

  def __init__(self, ch=(24, 48, 96, 128)):
    super().__init__()
    self.down = nn.ModuleList([_block(5 if i == 0 else ch[i - 1], c) for i, c in enumerate(ch)])
    self.up = nn.ModuleList([_block(ch[i] + ch[i + 1], ch[i]) for i in range(len(ch) - 2, -1, -1)])
    self.out = nn.Conv2d(ch[0], len(CLASSES), 1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    skips = []
    for i, block in enumerate(self.down):
      x = block(x if i == 0 else F.max_pool2d(x, 2, ceil_mode=True))
      skips.append(x)
    for block, skip in zip(self.up, reversed(skips[:-1])):
      x = block(torch.cat((F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip), 1))
    return self.out(x)


class Finder:
  def __init__(self, path: Path = WEIGHTS, device="cpu"):
    self.net = Net().to(device)
    self.net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    self.net.eval()

  @torch.inference_mode()
  def probabilities(self, rgb: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """[B,2,H,W] in 0..1. On a GPU in the training precision (bfloat16), twice as fast as float32."""
    x = features(rgb, depth)
    if x.is_cuda:
      self.net.to(memory_format=torch.channels_last)
      with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.sigmoid(self.net(x.to(memory_format=torch.channels_last))).float()
    return torch.sigmoid(self.net(x))


def pick(prob: torch.Tensor, depth: torch.Tensor, rays, threshold: float = 0.5, radius: float = 0.08,
         max_depth: float = MAX_DEPTH) -> torch.Tensor:
  """One object per picture: the pixels of the strongest spot of ``prob`` [B,H,W] and those within ``radius`` m of it.
  Returns a bool mask [B,H,W] (empty where nothing passes ``threshold``)."""
  rx, ry = rays
  pts = torch.stack((rx * depth, ry * depth, depth), dim=-1)
  good = (prob > threshold) & (depth > 0.1) & (depth < max_depth)
  score = F.avg_pool2d((prob * good.float())[:, None], 5, 1, 2)[:, 0] * good.float()
  b, h, w = score.shape
  seed = pts.reshape(b, h * w, 3)[torch.arange(b, device=prob.device), score.reshape(b, -1).argmax(1)]
  return good & ((pts - seed[:, None, None, :]).square().sum(-1) < radius**2)
