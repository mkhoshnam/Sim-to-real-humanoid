"""Step 63: train and test the lever-angle network (``g1pp.lever_net``).

  uv run python scripts/lever/train.py                 (train on output/lever/data/{train,val}, then test)
  uv run python scripts/lever/train.py --test-only

Each picture goes through exactly what the robot does: camera errors, the finder's plate mask, plate place and facing
from depth, the straightened view. Only the answer (the true angle) comes from the simulator. The test compares with
the hand-written dark-pixel rule on the same pictures.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from g1pp import finder as FD
from g1pp import lever_net as LN
from g1pp import perception as P
from g1pp import switch_perception as SP
from g1pp.tasks.pick_place.env_cfg import CAMERA_EXTRA

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finder"))
from train import augment, camera_errors  # noqa: E402  (the finder's picture errors)

FOVY = 42.0

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="output/lever/data")
ap.add_argument("--out", default=str(LN.WEIGHTS))
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--batch", type=int, default=192)
ap.add_argument("--test-only", action="store_true")
ap.add_argument("--device", default="cuda:0")


def load(folder: str) -> dict[str, torch.Tensor]:
  """Pictures that show a switch plate at all."""
  keys = ("rgb", "depth", "mask", "lever", "up")
  out = {k: [] for k in keys}
  for f in sorted(glob.glob(f"{folder}/*.npz")):
    z = np.load(f)
    lever = z["lever"]
    keep = np.isfinite(lever[:, :, 0]).any(1) & ((z["mask"] == 1).sum((1, 2)) >= 12)
    for k in keys:
      a = z[k][keep]
      out[k].append(torch.from_numpy(a.astype(np.int32)).to(torch.int16) if k == "depth" else torch.from_numpy(a))
  return {k: torch.cat(v) for k, v in out.items()}


class Pipeline:
  """Picture -> what the robot has in hand before reading the lever."""

  def __init__(self, device):
    self.dev = device
    self.finder = FD.Finder(device=device)
    self.noise = None
    self.R0 = P.optical_to_pelvis_rotation(torch.zeros(1, 3, device=device))[0]

  def __call__(self, data, idx, small: bool, train: bool):
    dev, n = self.dev, len(idx)
    if self.noise is None or self.noise_n != n:
      self.noise_n = n
      self.noise = P.SimPerceptionNoise(P.SimPerceptionNoiseCfg(**CAMERA_EXTRA), n, dev)
    rgb, depth = camera_errors(self.noise, data["rgb"][idx].to(dev), data["depth"][idx].to(dev).float() / 1000.0)
    if train:
      rgb, depth, _ = augment(rgb, depth, data["mask"][idx].to(dev).long())
    h, w = depth.shape[-2:]
    if small:  # the switch task's 160x90 camera
      w, h = 160, 90
      rgb = F.interpolate(rgb.permute(0, 3, 1, 2), size=(h, w), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
      depth = F.interpolate(depth[:, None], size=(h, w), mode="nearest")[:, 0]
    rays = P.pixel_rays(P.Intrinsics.from_fovy(w, h, FOVY), dev)
    mask = FD.pick(self.finder.probabilities(rgb, depth)[:, 0], depth, rays, max_depth=3.0)
    up = data["up"][idx].to(dev)
    up = F.normalize(up + 0.015 * torch.randn_like(up), dim=-1)  # the IMU estimate is not exact (about 1 degree)
    waist = torch.zeros(n, 3, device=dev)
    gravity = -(up @ self.R0.T)  # pelvis frame, as the IMU gives it
    mean, nrm, up_p, right, ok = SP.detect_switch(rgb, depth, rays, waist, gravity, min_plate=10, max_depth=3.0,
                                                  plate_mask=mask, frame_only=True)
    truth = data["lever"][idx].to(dev)  # [n,4,5]: centre, angle, share seen
    dist = torch.nan_to_num((truth[:, :, :3] - mean[:, None]).norm(dim=-1), nan=10.0)
    best = dist.argmin(1)
    row = truth[torch.arange(n, device=dev), best]
    ok = ok & (dist.gather(1, best[:, None])[:, 0] < 0.03)
    return dict(rgb=rgb, depth=depth, rays=rays, mask=mask, gravity=gravity, mean=mean, nrm=nrm, up=up_p, right=right,
                ok=ok, angle=row[:, 3], share=row[:, 4])


def jitter(b):
  """Turn and shift the straightened view at random: the answer turns with it, and plate-fit errors are covered."""
  n, dev = len(b["mean"]), b["mean"].device
  th = (torch.rand(n, device=dev) - 0.5) * math.pi
  c, s = th.cos()[:, None], th.sin()[:, None]
  right = c * b["right"] + s * b["up"]
  up = -s * b["right"] + c * b["up"]
  mean = b["mean"] + 0.006 * torch.randn(n, 3, device=dev)
  nrm = F.normalize(b["nrm"] + 0.06 * torch.randn(n, 3, device=dev), dim=-1)
  return mean, nrm, up, right, b["angle"] - th


def target(angle):
  return torch.stack((torch.sin(2 * angle), torch.cos(2 * angle)), dim=-1)


def degrees_off(feat, angle):
  got = 0.5 * torch.atan2(feat[:, 0], feat[:, 1])
  return torch.rad2deg((torch.remainder(got - angle + math.pi / 2, math.pi) - math.pi / 2).abs())


def answers(net, pipe, data, batch, small=False, seed=5):
  """Error (deg) and sureness for every picture with a visible lever."""
  torch.manual_seed(seed)
  errs, sure = [], []
  with torch.no_grad():
    for i in range(0, len(data["rgb"]) - batch + 1, batch):
      b = pipe(data, torch.arange(i, i + batch), small=small, train=False)
      out = net(LN.crop(b["rgb"], b["depth"], b["rays"], b["mean"], b["nrm"], b["up"], b["right"]))
      keep = b["ok"] & (b["share"] > 0.35)
      errs.append(degrees_off(F.normalize(out, dim=-1), b["angle"])[keep].cpu())
      sure.append(out.norm(dim=-1)[keep].cpu())
  return torch.cat(errs), torch.cat(sure)


def sure_line(errs, sure) -> float:
  """The lowest line at which what is answered is wrong by more than 30 deg in at most 0.3 % and by more than 8 deg in
  at most 8 % of cases."""
  for line in torch.quantile(sure, torch.linspace(0, 0.9, 91)).tolist():
    e = errs[sure > line]
    if float((e > 30).float().mean()) <= 0.003 and float((e > 8).float().mean()) <= 0.08:
      return line
  return float(torch.quantile(sure, 0.9))


def main():
  a = ap.parse_args()
  torch.manual_seed(1)
  dev = a.device
  pipe = Pipeline(dev)
  if not a.test_only:
    data, val = load(f"{a.data}/train"), load(f"{a.data}/val")
    n = len(data["rgb"])
    print(f"{n} training pictures with a plate, {len(val['rgb'])} kept apart", flush=True)
    net = LN.Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    steps = n // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=steps * a.epochs, pct_start=0.1)
    best = 1e9
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(a.epochs):
      net.train()
      t0, total = time.time(), 0.0
      order = torch.randperm(n)
      for k in range(steps):
        idx = order[k * a.batch:(k + 1) * a.batch].sort().values
        with torch.no_grad():
          b = pipe(data, idx, small=bool(torch.rand(1) < 0.4), train=True)
          mean, nrm, up, right, angle = jitter(b)
          x = LN.crop(b["rgb"], b["depth"], b["rays"], mean, nrm, up, right)[b["ok"]]
          y, seen = target(angle[b["ok"]]), (b["share"][b["ok"]] > 0.35).float()
          flip = torch.rand(len(x), device=dev) < 0.5  # a mirrored view shows the mirrored angle
          x = torch.where(flip[:, None, None, None], x.flip(-1), x)
          y = torch.stack((torch.where(flip, -y[:, 0], y[:, 0]), y[:, 1]), dim=-1)
        out = net(x)
        # pointing the right way, with length for certainty: hidden levers ask for length 0
        length = out.norm(dim=-1)
        direction = (out / length.clamp(min=1e-6)[:, None] * y).sum(-1)
        kappa = F.softplus(length - 1.0) + 1e-3
        # von Mises: -log p = log(2 pi I0(k)) - k cos(error)
        nll = torch.log(torch.special.i0e(kappa)) + kappa * (1 - direction)
        loss = (nll * seen).sum() / seen.sum().clamp(min=1) + 0.05 * (length * (1 - seen)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        total += float(loss)
      net.eval()
      e, _ = answers(net, pipe, val, a.batch)
      torch.manual_seed(100 + epoch)
      score = float(e.clamp(max=45).mean())
      print(f"epoch {epoch + 1}/{a.epochs}: train {total / steps:.4f}, kept apart: median {float(e.median()):.2f} deg, "
            f"within 8 deg {float((e < 8).float().mean()):.3f}, {time.time() - t0:.0f} s", flush=True)
      if score < best:
        best = score
        torch.save({"net": net.state_dict(), "line": 0.0}, a.out)
    # the line above which an answer is taken, chosen on the kept-apart pictures
    net.load_state_dict(torch.load(a.out, map_location=dev, weights_only=True)["net"])
    net.eval()
    e, sure = answers(net, pipe, val, a.batch)
    line = sure_line(e, sure)
    print(f"line {line:.2f}: takes {float((sure > line).float().mean()):.3f} of the kept-apart pictures", flush=True)
    torch.save({"net": net.state_dict(), "line": line}, a.out)

  # test: the network against the hand-written rule, same pictures, both camera sizes
  test = load(f"{a.data}/test")
  net = LN.LeverNet(a.out, device=dev)
  result = {"pictures": len(test["rgb"])}
  for small in (False, True):
    torch.manual_seed(9)
    got = {"network": [], "hand-written": []}
    visible = 0
    for i in range(0, len(test["rgb"]) - a.batch + 1, a.batch):
      b = pipe(test, torch.arange(i, i + a.batch), small=small, train=False)
      keep = b["ok"] & (b["share"] > 0.35)
      visible += int(keep.sum())
      feat, readable = net.read(b["rgb"], b["depth"], b["rays"], b["mean"], b["nrm"], b["up"], b["right"])
      hand = SP.detect_switch(b["rgb"], b["depth"], b["rays"], torch.zeros(a.batch, 3, device=dev), b["gravity"],
                              min_plate=10, max_depth=3.0, plate_mask=b["mask"])
      for name, f, ok in (("network", feat, readable), ("hand-written", hand[2], hand[3])):
        got[name].append(degrees_off(f, b["angle"])[keep & ok].cpu())
    name_size = "160x90" if small else "256x144"
    for name, errs in got.items():
      e = torch.cat(errs)
      result[f"{name} {name_size}"] = {
        "answered": round(len(e) / max(visible, 1), 4), "median_deg": round(float(e.median()), 2),
        "within_8_deg": round(float((e < 8).float().mean()), 4), "off_over_30_deg": round(float((e > 30).float().mean()), 4)}
    result[f"plates with a visible lever {name_size}"] = visible
  print(json.dumps(result, indent=2))
  Path(a.out).with_name("test_results.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
