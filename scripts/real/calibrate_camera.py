"""Head-camera extrinsic calibration from recorded real-robot data (same code as the sim check).

Recording (on the robot, arm moved slowly to each pose in src/g1pp/calib_poses.json, a green 4 cm ball on a post
on top of the right wrist at calib.MARKER_POS; wait until the arm encoders report rest, then save K frames):
  <dir>/pose_XX_fK_color.png  aligned colour image at full resolution (16:9), RGB
  <dir>/pose_XX_fK_depth.png  aligned depth, uint16 mm
  <dir>/pose_XX.json          {"joints": {joint_name: measured angle [rad], ...}, "intrinsics": {"fx","fy","cx","cy"}}

  uv run python scripts/real/calibrate_camera.py <dir> [--out camera_calib.json]

Writes R, p (torso_link -> optical), depth_scale, the fit residual and an ok flag. Use with
perception.optical_to_pelvis(..., cam_R=R, cam_p=p) and depth * depth_scale (calib.load / calib.load_depth_scale).
Sim check of the whole procedure: scripts/dev/check_calibration.py calib.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import imageio.v2 as iio
import numpy as np
import torch

from g1pp import calib as C
from g1pp import perception as P


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("dir")
  ap.add_argument("--out", default="camera_calib.json")
  a = ap.parse_args()
  d = Path(a.dir)
  frames = defaultdict(list)
  for f in sorted(d.glob("pose_*_f*_color.png")):
    frames[f.name.split("_f")[0]].append(f)
  fk = C.MarkerFK()
  pts_opt, pts_tor, used = [], [], []
  for pose, files in sorted(frames.items()):
    meta = json.loads((d / f"{pose}.json").read_text())
    rgb0 = iio.imread(files[0])
    h, w = rgb0.shape[:2]
    k = meta["intrinsics"]
    K = P.Intrinsics(w, h, k["fx"], k["fy"], k["cx"], k["cy"])
    rays = P.pixel_rays(K, "cpu")
    p_fk = fk(meta["joints"])
    uv = C.predict_pixel(torch.tensor(p_fk, dtype=torch.float32)[None], K)
    win = C.window_mask((1, h, w), uv, C.search_radius_px(K))
    pts = []
    for f in files:
      rgb = torch.tensor(iio.imread(f)[..., :3]).float()[None]
      dep = torch.tensor(iio.imread(str(f).replace("_color.png", "_depth.png")).astype(np.float32) / 1000.0)[None]
      m = C.green_mask(rgb) & win
      pt, ok = C.marker_point_optical(dep, m, rays, min_pixels=50)
      if ok[0]:
        pts.append(pt[0].numpy())
    if len(pts) >= max(1, len(files) // 2):
      pts_opt.append(np.mean(pts, 0))
      pts_tor.append(p_fk)
      used.append(pose)
    else:
      print(f"{pose}: marker not found in enough frames ({len(pts)}/{len(files)}), skipped")
  assert len(pts_opt) >= 6, f"only {len(pts_opt)} usable poses (need >= 6)"
  cal = C.calibrate(np.array(pts_opt), np.array(pts_tor))
  r_nom, p_nom = (x.numpy() for x in P.torso_T_optical_nominal())
  dp, dr = C.extrinsic_error(cal["R"], cal["p"], r_nom, p_nom)
  cal.update(poses_used=used, change_from_nominal_mm=round(1000 * dp, 2), change_from_nominal_deg=round(dr, 3))
  C.save(a.out, cal)
  print(f"{len(used)} poses, rms residual {1000 * cal['rms_residual_m']:.1f} mm, depth scale {cal['depth_scale']:.4f}, "
        f"mount differs from nominal by {1000 * dp:.1f} mm / {dr:.2f} deg, ok={cal['ok']} -> {a.out}")
  if not cal["ok"]:
    print("NOT OK: check the marker position on the wrist, lighting, and that the arm was at rest at each pose")


if __name__ == "__main__":
  main()
