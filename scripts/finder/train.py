"""Train the finder (step 57). Camera errors and picture changes are applied here, on the fly.

  uv run python scripts/finder/train.py --data output/finder/data --out output/finder
"""

from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from g1pp import finder as FD
from g1pp import perception as P
from g1pp.tasks.pick_place.env_cfg import CAMERA_EXTRA

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="output/finder/data")
ap.add_argument("--out", default="output/finder")
ap.add_argument("--name", default="finder.pt", help="step 63: button.pt for the cap / lit-lamp network")
ap.add_argument("--epochs", type=int, default=24)
ap.add_argument("--batch", type=int, default=96)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--device", default="cuda:0")


def load(folder: str):
  rgb, depth, mask = [], [], []
  for f in sorted(glob.glob(f"{folder}/*.npz")):
    z = np.load(f)
    rgb.append(torch.from_numpy(z["rgb"]))
    depth.append(torch.from_numpy(z["depth"].astype(np.int32)).to(torch.int16))  # mm, up to 20 m
    mask.append(torch.from_numpy(z["mask"]))
  return torch.cat(rgb), torch.cat(depth), torch.cat(mask)


def camera_errors(noise: P.SimPerceptionNoise, rgb, depth):
  """The D435 error model of the earlier tasks, new random settings for every picture."""
  ids = torch.arange(len(rgb), device=rgb.device)
  noise.reset(ids)
  noise.prev_ok[:] = False
  d = noise.corrupt_depth(depth)
  c = noise.corrupt_rgb(rgb)
  return c.float(), d


def augment(rgb, depth, mask):
  """Further changes a real camera or room may bring: colour casts, blur, things in front, size, mirroring."""
  n, dev = len(rgb), rgb.device
  u = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(*s, device=dev)  # noqa: E731
  c = rgb.permute(0, 3, 1, 2)
  c = c * u(0.6, 1.4, n, 1, 1, 1) + u(-30, 30, n, 1, 1, 1)
  c = c * u(0.85, 1.15, n, 3, 1, 1)
  grey = c.mean(1, keepdim=True)
  c = grey + (c - grey) * u(0.4, 1.4, n, 1, 1, 1)
  soft = F.avg_pool2d(F.pad(c, (1, 1, 1, 1), mode="replicate"), 3, 1)
  c = torch.where(u(0, 1, n, 1, 1, 1) < 0.3, soft, c)
  c = c + torch.randn_like(c) * u(0, 6, n, 1, 1, 1)
  h, w = c.shape[-2:]
  yy, xx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
  for _ in range(2):  # patches in front: flat colour, depth of something close (a hand, a cable, a tag)
    on = u(0, 1, n) < 0.25
    cx, cy, rx, ry = u(0, w, n), u(0, h, n), u(3, 20, n), u(3, 20, n)
    patch = on[:, None, None] & ((xx - cx[:, None, None]).abs() < rx[:, None, None]) & (
      (yy - cy[:, None, None]).abs() < ry[:, None, None])
    c = torch.where(patch[:, None], u(0, 255, n, 3, 1, 1), c)
    depth = torch.where(patch, u(0.2, 0.6, n)[:, None, None], depth)
    mask = torch.where(patch, 0, mask)
  return c.clamp(0, 255).permute(0, 2, 3, 1), depth, mask


def rescale(x, mask, scale: float):
  size = (int(round(x.shape[-2] * scale / 8)) * 8, int(round(x.shape[-1] * scale / 8)) * 8)
  return (F.interpolate(x, size=size, mode="bilinear", align_corners=False),
          F.interpolate(mask.float()[:, None], size=size, mode="nearest")[:, 0].long())


def loss_fn(logits, mask):
  target = torch.stack(((mask == 1), (mask == 2)), 1).float()
  bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=torch.full((1, 2, 1, 1), 4.0,
                                                                                 device=logits.device))
  p = torch.sigmoid(logits)
  inter = (p * target).sum((0, 2, 3))
  dice = 1 - (2 * inter + 1) / (p.sum((0, 2, 3)) + target.sum((0, 2, 3)) + 1)
  return bce + dice.mean()


def main():
  a = ap.parse_args()
  torch.manual_seed(a.seed)
  dev = a.device
  rgb, depth, mask = load(f"{a.data}/train")
  vrgb, vdepth, vmask = load(f"{a.data}/val")
  print(f"{len(rgb)} training pictures, {len(vrgb)} kept apart", flush=True)
  noise = P.SimPerceptionNoise(P.SimPerceptionNoiseCfg(**CAMERA_EXTRA), a.batch, dev)
  net = FD.Net().to(dev).to(memory_format=torch.channels_last)  # about 1.5x faster convolutions
  opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
  steps = len(rgb) // a.batch
  sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps * a.epochs, pct_start=0.1)
  Path(a.out).mkdir(parents=True, exist_ok=True)
  # the kept-apart pictures, distorted once, the same at every epoch
  torch.manual_seed(a.seed + 1)
  vx = []
  for i in range(0, len(vrgb) - a.batch + 1, a.batch):
    c, d = camera_errors(noise, vrgb[i:i + a.batch].to(dev), vdepth[i:i + a.batch].to(dev).float() / 1000.0)
    vx.append((FD.features(c, d).cpu(), vmask[i:i + a.batch].long()))
  torch.manual_seed(a.seed)
  best = 1e9
  for epoch in range(a.epochs):
    net.train()
    t0, total = time.time(), 0.0
    order = torch.randperm(len(rgb))
    for k in range(steps):
      idx = order[k * a.batch:(k + 1) * a.batch].sort().values
      c, d = camera_errors(noise, rgb[idx].to(dev), depth[idx].to(dev).float() / 1000.0)
      c, d, m = augment(c, d, mask[idx].to(dev).long())
      x = FD.features(c, d)
      if torch.rand(1).item() < 0.5:
        x, m = x.flip(-1), m.flip(-1)
      x, m = rescale(x, m, float(np.random.choice((0.625, 0.8, 1.0, 1.25))))  # 160x88 ... 320x184
      x = x.contiguous(memory_format=torch.channels_last)
      with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = net(x)
      loss = loss_fn(logits.float(), m)
      opt.zero_grad(set_to_none=True)
      loss.backward()
      opt.step()
      sched.step()
      total += float(loss)
    net.eval()
    with torch.inference_mode():
      v, inter, union = 0.0, torch.zeros(2), torch.zeros(2)
      for x, m in vx:
        out = net(x.to(dev))
        v += float(loss_fn(out, m.to(dev)))
        p = out.sigmoid().cpu() > 0.5
        t = torch.stack((m == 1, m == 2), 1)
        inter += (p & t).sum((0, 2, 3)).float()
        union += (p | t).sum((0, 2, 3)).float()
    v /= len(vx)
    iou = (inter / union.clamp(min=1)).tolist()
    print(f"epoch {epoch + 1}/{a.epochs}: train {total / steps:.4f}, kept apart {v:.4f}, overlap class 1 {iou[0]:.3f} "
          f"class 2 {iou[1]:.3f}, {time.time() - t0:.0f} s", flush=True)
    if v < best:
      best = v
      torch.save(net.state_dict(), Path(a.out) / a.name)


if __name__ == "__main__":
  main()
