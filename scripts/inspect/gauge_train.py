"""Train the needle network of ``g1pp.gauge_net`` on the flattened dials of ``gauge_data.py``.

  uv run python scripts/inspect/gauge_train.py --epochs 40
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from g1pp import gauge_net as GN

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/inspect/gauge_net"


def augment(x: torch.Tensor) -> torch.Tensor:
  """x [B,3,H,W] 0..1. The errors of finding the dial (shift, size, turn) and of the camera (light, blur, noise).
  Turning the whole dial does not change its value, so the label stays."""
  b, dev = len(x), x.device
  u = lambda lo, hi: lo + (hi - lo) * torch.rand(b, device=dev)  # noqa: E731
  a, s = u(-math.radians(10), math.radians(10)), u(0.9, 1.1)
  theta = torch.zeros(b, 2, 3, device=dev)
  theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = s * a.cos(), -s * a.sin(), s * a.sin(), s * a.cos()
  theta[:, 0, 2], theta[:, 1, 2] = u(-0.07, 0.07), u(-0.07, 0.07)
  grid = torch.nn.functional.affine_grid(theta, x.shape, align_corners=False)
  x = torch.nn.functional.grid_sample(x, grid, padding_mode="border", align_corners=False)
  soft = torch.nn.functional.avg_pool2d(x, 3, 1, 1)
  x = torch.where(torch.rand(b, 1, 1, 1, device=dev) < 0.3, soft, x)
  x = x * u(0.6, 1.4)[:, None, None, None] * (1 + 0.1 * (torch.rand(b, 3, 1, 1, device=dev) - 0.5))
  x = x + u(-0.1, 0.1)[:, None, None, None] + torch.randn_like(x) * u(0.0, 0.03)[:, None, None, None]
  return x.clamp(0, 1)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--epochs", type=int, default=40)
  ap.add_argument("--batch", type=int, default=384)
  ap.add_argument("--lr", type=float, default=1.5e-3)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--data", default=str(OUT), help="folder with data_*.npz")
  ap.add_argument("--weights", default=str(GN.WEIGHTS))
  a = ap.parse_args()
  torch.manual_seed(1)
  torch.set_num_threads(4)
  dev = a.device
  shards = [np.load(p) for p in sorted(Path(a.data).glob("data_*.npz"))]
  data = {k: np.concatenate([s[k] for s in shards]) for k in ("crop", "frac", "start", "sweep", "seed")}
  val = data["seed"] % 20 == 7  # whole scenes kept apart
  img = torch.from_numpy(data["crop"]).permute(0, 3, 1, 2)
  frac = torch.from_numpy(data["frac"])
  spec = GN.spec_features(data["start"], data["sweep"])
  tr, va = torch.from_numpy(np.flatnonzero(~val)), torch.from_numpy(np.flatnonzero(val))
  print(f"pictures: {len(tr)} to train, {len(va)} kept apart ({len(np.unique(data['seed']))} gauges)", flush=True)

  net = GN.NeedleNet().to(dev)
  opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.05)
  steps = a.epochs * (len(tr) // a.batch)
  sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
  centres = GN.bin_centres().to(dev)
  t0 = time.time()
  for epoch in range(a.epochs):
    net.train()
    order = tr[torch.randperm(len(tr))]
    total = 0.0
    for i in range(len(tr) // a.batch):
      j = order[i * a.batch:(i + 1) * a.batch]
      x = augment(img[j].to(dev).float() / 255)
      target = torch.exp(-0.5 * ((centres[None] - frac[j].to(dev)[:, None]) / 0.006) ** 2)
      target = target / target.sum(-1, keepdim=True)
      loss = -(target * net(x, spec[j].to(dev)).log_softmax(-1)).sum(-1).mean()
      opt.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
      opt.step()
      sched.step()
      total += loss.item()
    net.eval()
    with torch.no_grad():
      got = [GN.decode(net(img[j].to(dev).float() / 255, spec[j].to(dev))) for j in va.split(512)]
      est = torch.cat([g[0] for g in got]).cpu()
      conf = torch.cat([g[1] for g in got]).cpu()
    err = (est - frac[va]).abs()
    sure = conf > 0.9
    print(f"epoch {epoch + 1}: loss {total / max(len(tr) // a.batch, 1):.3f}; kept apart: median error "
          f"{100 * err.median():.2f}% of scale, within 2%: {100 * (err <= 0.02).float().mean():.1f}%, sure "
          f"{100 * sure.float().mean():.1f}% with wrong among sure {100 * (err[sure] > 0.02).float().mean():.2f}% "
          f"({time.time() - t0:.0f} s)", flush=True)
    torch.save({"model": net.state_dict(), "min_conf": 0.9, "epoch": epoch + 1}, a.weights)


if __name__ == "__main__":
  main()
