"""Test the button and lamp finder (step 63) on scenes it never saw, with camera errors, against the colour rules.

  uv run python scripts/finder/eval_button.py --data output/button/data/test

Both go through the same ``detect_button`` the robot runs; only the pixels of the red cap and the lit lamp differ.
"Found" = a button in view (within 1.5 m) reported within 3 cm of the truth. "False report" = a button reported where
there is none within 8 cm. "Lamp" counts only found buttons: lit lamps read as lit, and dark ones read as lit.
The true positions are used for scoring only.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from g1pp import button_perception as BP
from g1pp import finder as FD
from g1pp import perception as P
from g1pp.tasks.pick_place.env_cfg import CAMERA_EXTRA

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="output/button/data/test")
ap.add_argument("--weights", default=str(FD.BUTTON_WEIGHTS))
ap.add_argument("--out", default="output/button/test_results.json")
ap.add_argument("--device", default="cuda:0")
args = ap.parse_args()
dev, B = args.device, 100

files = sorted(glob.glob(f"{args.data}/*.npz"))
rgb = torch.from_numpy(np.concatenate([np.load(f)["rgb"] for f in files]))
depth = torch.from_numpy(np.concatenate([np.load(f)["depth"].astype(np.float32) for f in files]) / 1000.0)
truth = torch.from_numpy(np.concatenate([np.load(f)["truth"] for f in files]))  # [N,4,4]: class, x, y, z (camera)
mask_t = torch.from_numpy(np.concatenate([np.load(f)["mask"] for f in files]))
up = torch.from_numpy(np.concatenate([np.load(f)["up"] for f in files]))
N = len(rgb)
finder = FD.Finder(Path(args.weights), dev)
waist = torch.zeros(B, 3, device=dev)
R = P.optical_to_pelvis_rotation(waist)
res = {"pictures": N // B * B}
for h, w in ((144, 256), (90, 160)):
  torch.manual_seed(7)
  noise = P.SimPerceptionNoise(P.SimPerceptionNoiseCfg(**CAMERA_EXTRA), B, dev)
  rays = P.pixel_rays(P.Intrinsics.from_fovy(w, h, 42.0), dev)
  stats = {k: dict(visible=0, found=0, reports=0, false=0, err=[], lit=0, lit_read=0, dark=0, dark_read=0)
           for k in ("network", "colour rule")}
  for i in range(0, N - B + 1, B):
    noise.reset(torch.arange(B, device=dev))
    noise.prev_ok[:] = False
    d = noise.corrupt_depth(depth[i:i + B].to(dev))
    c = noise.corrupt_rgb(rgb[i:i + B].to(dev)).float()
    seen = mask_t[i:i + B].to(dev).float()
    if (h, w) != d.shape[-2:]:
      c = F.interpolate(c.permute(0, 3, 1, 2), size=(h, w), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
      d = F.interpolate(d[:, None], size=(h, w), mode="nearest")[:, 0]
      seen = F.interpolate(seen[:, None], size=(h, w), mode="nearest")[:, 0]
    u = F.normalize(up[i:i + B].to(dev), dim=-1)
    gravity = -torch.einsum("bij,bj->bi", R, u)
    tr = truth[i:i + B].to(dev)
    pts = torch.stack([P.optical_to_pelvis(tr[:, k, 1:], waist) for k in range(4)], dim=1)
    prob = finder.probabilities(c, d)
    masks = {"network": (FD.pick(prob[:, 0], d, rays, radius=0.05, max_depth=1.5), prob[:, 1] > 0.5),
             "colour rule": (None, None)}
    for name, (cap, lamp_mask) in masks.items():
      out, ok, lamp = BP.detect_button(c, d, rays, waist, gravity, cap_mask=cap, lamp_mask=lamp_mask)
      dist = torch.nan_to_num((pts - out[:, None, :3]).norm(dim=-1), nan=10.0)
      cap_d = torch.where(tr[..., 0] == 1, dist, 10.0)
      near, which = cap_d.min(1)
      there = (tr[..., 0] == 1) & (torch.nan_to_num(tr[..., 1:].norm(dim=-1), nan=10.0) < 1.5)
      visible = there.any(1) & ((seen == 1).sum((1, 2)) >= (20 if h == 144 else 12))
      found = visible & ok & (near < 0.03)
      # is the found button's own lamp lit? (a lit lamp sits about 6 cm above the cap)
      cap_at = pts[torch.arange(B, device=dev), which]
      lamp_d = torch.where(tr[..., 0] == 2, torch.nan_to_num((pts - cap_at[:, None]).norm(dim=-1), nan=10.0), 10.0)
      lit = lamp_d.min(1).values < 0.09
      s = stats[name]
      s["visible"] += int(visible.sum())
      s["found"] += int(found.sum())
      s["reports"] += int(ok.sum())
      s["false"] += int((ok & (near > 0.08)).sum())
      s["err"] += near[found].tolist()
      s["lit"] += int((found & lit).sum())
      s["lit_read"] += int((found & lit & lamp).sum())
      s["dark"] += int((found & ~lit).sum())
      s["dark_read"] += int((found & ~lit & lamp).sum())
  for name, s in stats.items():
    res[f"{name} {w}x{h}"] = {
      "pictures_with_button": s["visible"], "found": round(s["found"] / max(s["visible"], 1), 4),
      "reports": s["reports"], "false_reports_share": round(s["false"] / max(s["reports"], 1), 4),
      "centre_error_median_mm": round(1000 * float(np.median(s["err"])), 1) if s["err"] else None,
      "lit_lamps_read_lit": round(s["lit_read"] / max(s["lit"], 1), 4),
      "dark_lamps_read_lit": round(s["dark_read"] / max(s["dark"], 1), 4)}
print(json.dumps(res, indent=2))
Path(args.out).write_text(json.dumps(res, indent=2))
