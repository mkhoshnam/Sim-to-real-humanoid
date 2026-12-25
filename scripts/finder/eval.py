"""Test the finder on scenes it never saw, with camera errors, against the colour rule it replaces.

  uv run python scripts/finder/eval.py --data output/finder/data/test

"Found" = the reported position is within 3 cm of the true centre. "False report" = a position is reported in a picture
and there is no such object within 8 cm of it. The true positions are used for scoring only.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from g1pp import finder as FD
from g1pp import perception as P
from g1pp.switch_perception import yellow_mask
from g1pp.tasks.pick_place.env_cfg import CAMERA_EXTRA

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="output/finder/data/test")
ap.add_argument("--weights", default=str(FD.WEIGHTS))
ap.add_argument("--threshold", type=float, default=0.5)
ap.add_argument("--out", default=None)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()
dev = args.device
torch.manual_seed(args.seed)

files = sorted(glob.glob(f"{args.data}/*.npz"))
rgb = torch.from_numpy(np.concatenate([np.load(f)["rgb"] for f in files]))
depth = torch.from_numpy(np.concatenate([np.load(f)["depth"].astype(np.float32) for f in files]) / 1000.0)
truth = torch.from_numpy(np.concatenate([np.load(f)["truth"] for f in files]))  # [N,4,4]: class, x, y, z (camera)
mask_t = torch.from_numpy(np.concatenate([np.load(f)["mask"] for f in files]))
N, H, W = depth.shape
rays = P.pixel_rays(P.Intrinsics.from_fovy(W, H, 42.0), dev)
finder = FD.Finder(Path(args.weights), dev)
B = 100
noise = P.SimPerceptionNoise(P.SimPerceptionNoiseCfg(**CAMERA_EXTRA), B, dev)


def centre(mask, d):
  c, n, ok = P.masked_centroid_optical(d, mask, rays, 8, max_depth=FD.MAX_DEPTH, band=0.05)
  return c, ok


methods = {"finder plate": (1, "net", 0), "colour rule plate": (1, "colour", None), "finder dial": (2, "net", 1)}
stats = {k: {"visible": 0, "found": 0, "reports": 0, "false": 0, "err": []} for k in methods}
for i in range(0, N, B):
  k = min(B, N - i)
  if k < B:
    break
  noise.reset(torch.arange(B, device=dev))
  noise.prev_ok[:] = False
  d = noise.corrupt_depth(depth[i:i + B].to(dev))
  c = noise.corrupt_rgb(rgb[i:i + B].to(dev)).float()
  prob = finder.probabilities(c, d)
  tr = truth[i:i + B].to(dev)
  seen = mask_t[i:i + B].to(dev)
  for name, (cls, how, ch) in methods.items():
    if how == "net":
      m = FD.pick(prob[:, ch], d, rays, args.threshold)
    else:  # the rule of switch_perception.detect_switch (open_px 0, as the walk uses it)
      m = yellow_mask(c) & (d > 0.1) & (d < FD.MAX_DEPTH)
    pos, ok = centre(m, d)
    pts = tr[..., 1:]
    dist = (pts - pos[:, None, :]).norm(dim=-1)
    dist = torch.where(tr[..., 0] == cls, dist, torch.full_like(dist, float("inf")))  # nan rows drop out too
    near = torch.nan_to_num(dist, nan=float("inf")).amin(1)
    # "visible": at least 12 labelled pixels of that class in the picture
    visible = (seen == cls).sum((1, 2)) >= 12
    s = stats[name]
    s["visible"] += int(visible.sum())
    s["found"] += int((visible & ok & (near < 0.03)).sum())
    s["reports"] += int(ok.sum())
    s["false"] += int((ok & (near > 0.08)).sum())
    s["err"] += near[visible & ok & (near < 0.03)].tolist()

res = {"pictures": N // B * B, "threshold": args.threshold}
for name, s in stats.items():
  res[name] = {"pictures_with_it": s["visible"], "found": round(s["found"] / max(s["visible"], 1), 4),
               "reports": s["reports"], "false_reports_share": round(s["false"] / max(s["reports"], 1), 4),
               "centre_error_median_mm": round(1000 * float(np.median(s["err"])), 1) if s["err"] else None}
print(json.dumps(res, indent=2))
if args.out:
  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  Path(args.out).write_text(json.dumps(res, indent=2))
