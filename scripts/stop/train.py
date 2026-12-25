"""Step 60: train the "when to stop walking" network on the trial-and-error records of ``data.py``."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from g1pp import when_to_work as WW

ap = argparse.ArgumentParser()
ap.add_argument("--data", nargs="+", default=["output/when_to_work/data.pt"])
ap.add_argument("--weights", default=str(WW.WEIGHTS))
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()

torch.manual_seed(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
d = [torch.load(f, weights_only=False) for f in args.data]
x, y = torch.cat([a["x"] for a in d]).to(dev), torch.cat([a["y"] for a in d]).float().to(dev)
n_val = len(x) // 10  # the last tenth: other rollouts than training
tr, va = slice(0, len(x) - n_val), slice(len(x) - n_val, len(x))
net = WW.Net(x.shape[1]).to(dev)
net.mean.copy_(x[tr].mean(0))
net.std.copy_(x[tr].std(0).clamp_min(1e-3))
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
loss_fn = torch.nn.BCEWithLogitsLoss()
best = float("inf")
for epoch in range(args.epochs):
  net.train()
  for i in torch.randperm(tr.stop, device=dev).split(512):
    opt.zero_grad()
    loss_fn(net(x[i]), y[i]).backward()
    opt.step()
  sched.step()
  net.eval()
  with torch.no_grad():
    p = torch.sigmoid(net(x[va]))
    v = float(loss_fn(net(x[va]), y[va]))
  if v < best:
    best = v
    Path(args.weights).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict()}, args.weights)
    kept = {th: (round(float((p > th).float().mean()), 3), round(float(y[va][p > th].mean()), 3) if bool((p > th).any()) else None)
            for th in (0.5, 0.7, 0.9)}
  if epoch % 10 == 9:
    print(f"epoch {epoch + 1}: held-out loss {v:.3f} (best {best:.3f})", flush=True)
print(f"{len(x)} records, worked {float(y.mean()):.3f}; held-out: line -> (share of moments above, of those worked) {kept}")
