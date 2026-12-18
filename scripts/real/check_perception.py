"""Run the exact robot perception on recorded real D435 frames; check masks, positions and colour thresholds.

No robot motion needed: put the cube and plate on the table, stand the robot as for the task, record a few frames.

Input directory, per frame <name>:
  <name>_color.png   aligned colour image, 16:9 (e.g. 1280x720 or 848x480), RGB
  <name>_depth.png   depth aligned to colour, uint16, millimetres (0 = invalid)
  <name>.json        optional: {"waist_q": [yaw, roll, pitch] (rad, encoders),
                                "intrinsics": {"fx":..,"fy":..,"cx":..,"cy":..} (of the colour stream),
                                "cube_pelvis": [x,y,z], "plate_pelvis": [x,y,z] (tape-measured, optional)}

  uv run python scripts/real/check_perception.py <dir> [--calib camera_calib.json] [--seg color_seg.json]
         [--write_seg suggested_seg.json] [--out output/real]

For a short continuous clip, add --sequence. Each frame JSON then needs waist_q sampled at exposure,
intrinsics, capture_s and arrival_s (seconds, on the same monotonic clock). report.json includes
the 13 v13 camera features at each 50 Hz tick and measured capture-to-arrival delay.

Output: <out>/masks.png (colour | current masks | grown objects per frame) and <out>/report.json with, per frame,
the cube/plate position the policy would receive (pelvis frame), the error against tape measurements if given (the
estimate is the centroid of the visible surface: expect ~1-2 cm towards the camera / up vs the object centre, the same
bias as in training), and the
colour statistics of the cube and plate. It suggests thresholds from the real colour statistics: the policy only receives
positions, so thresholds can be retuned on the robot without retraining, as long as the positions stay accurate.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import imageio.v2 as iio
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from g1pp import calib as C
from g1pp import perception as P

W, H, FOVY = 128, 72, 42.0  # what the policy's perception was trained with (16:9 D435 colour, fovy 42)
CUBE_BAND, PLATE_BAND, MIN_PX = 0.05, 0.10, 4


def load_frame(d: Path, name: str):
  rgb = iio.imread(d / f"{name}_color.png")[..., :3]
  dep = iio.imread(d / f"{name}_depth.png").astype(np.float32) / 1000.0
  meta = json.loads((d / f"{name}.json").read_text()) if (d / f"{name}.json").exists() else {}
  h0, w0 = rgb.shape[:2]
  if dep.shape != (h0, w0):
    raise ValueError(f"{name}: depth must be aligned to the colour image at {w0}x{h0}")
  assert abs(w0 / h0 - 16 / 9) < 0.02, f"{name}: expected a 16:9 colour stream, got {w0}x{h0}"
  x = torch.tensor(rgb).permute(2, 0, 1)[None].float()
  rgb_s = F.interpolate(x, size=(H, W), mode="area")[0].permute(1, 2, 0)
  dep_s = torch.tensor(dep)[None, None]
  dep_s = F.interpolate(dep_s, size=(H, W), mode="nearest-exact")[0, 0]  # nearest to the output pixel centre
  k = meta.get("intrinsics")
  if k:
    sx, sy = W / w0, H / h0
    K = P.Intrinsics(W, H, k["fx"] * sx, k["fy"] * sy, (k["cx"] + 0.5) * sx - 0.5, (k["cy"] + 0.5) * sy - 0.5)
  else:
    K = P.Intrinsics.from_fovy(W, H, FOVY)
  return rgb_s, dep_s, K, meta


def grow(strong: np.ndarray, weak: np.ndarray, px: int = 2) -> np.ndarray:
  """The object incl. its shaded faces and edges: the current mask plus weak pixels within ``px`` of it (bounded, so
  a same-hue table touching the object is not swallowed)."""
  if not strong.any():
    return np.zeros_like(strong)
  return strong | (weak & ndimage.binary_dilation(strong, iterations=px))


def hsv_stats(h, s, v, m):
  if m.sum() == 0:
    return None
  hh = np.where(h > 180, h - 360, h)[m]
  q = lambda a: [round(float(np.percentile(a, p)), 3) for p in (1, 5, 50, 95, 99)]  # noqa: E731
  return {"n_px": int(m.sum()), "hue_p1_5_50_95_99": q(hh), "sat": q(s[m]), "val": q(v[m])}


def replay_sequence(frames):
  """Sample the latest available exposure at each control tick, using only recorded sensor data."""
  dt = 0.02
  frames = sorted(frames, key=lambda frame: frame[1])  # arrival order
  start = min(capture for capture, _, _ in frames)
  tracker = P.RGBDTracker(1, "cpu", dt, cube_velocity=True)
  delay_ms = [1000 * (arrival - capture) for capture, arrival, _ in frames]
  dummy = (torch.zeros(1, 3), torch.zeros(1, dtype=torch.bool))
  cursor, ticks = 0, []
  for step in range(int(np.ceil((frames[-1][1] - start) / dt)) + 1):
    now = start + step * dt
    newest = None
    while cursor < len(frames) and frames[cursor][1] <= now:
      frame = frames[cursor]
      if newest is None or frame[0] > newest[0]:
        newest = frame
      cursor += 1
    if newest is None:
      capture, objects = 0.0, (dummy, dummy)
    else:
      capture, _, objects = newest
    obs = tracker.update(*objects, torch.tensor([capture], dtype=torch.float64), torch.tensor([newest is not None]))
    ticks.append({"t_s": step * dt, "objects": obs[0].tolist()})
  return {"start_s": start, "arrival_delay_ms_p50_p95": np.percentile(delay_ms, [50, 95]).tolist(),
          "ticks": ticks}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("dir")
  ap.add_argument("--calib", default=None, help="camera_calib.json from the hand-eye calibration (default: nominal mount)")
  ap.add_argument("--seg", default=None, help="colour thresholds json (default: the trained ColorSegCfg)")
  ap.add_argument("--write_seg", default=None)
  ap.add_argument("--out", default="output/real")
  ap.add_argument("--sequence", action="store_true", help="replay a timestamped clip at the v13 policy rate")
  a = ap.parse_args()
  d, out = Path(a.dir), Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  seg = P.ColorSegCfg()
  if a.seg:
    seg = P.ColorSegCfg(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in json.loads(Path(a.seg).read_text()).items()})
  cam_R, cam_p = C.load(a.calib) if a.calib else P.torso_T_optical_nominal()
  depth_scale = C.load_depth_scale(a.calib) if a.calib else 1.0
  names = sorted(p.name[:-len("_color.png")] for p in d.glob("*_color.png"))
  assert names, f"no *_color.png in {d}"
  report, tiles, cube_px, plate_px, bg_red, bg_blue = {"frames": {}}, [], [], [], [], []
  frames = []
  for nm in names:
    rgb, dep, K, meta = load_frame(d, nm)
    dep *= depth_scale
    if a.sequence:
      required = ("capture_s", "arrival_s", "waist_q", "intrinsics")
      if any(k not in meta for k in required) or not meta["intrinsics"]:
        raise ValueError(f"{nm}: sequence mode requires {', '.join(required)}")
      capture, arrival = float(meta["capture_s"]), float(meta["arrival_s"])
      waist = np.asarray(meta["waist_q"])
      if not np.isfinite([capture, arrival]).all() or arrival < capture:
        raise ValueError(f"{nm}: expected finite capture_s <= arrival_s on the same clock")
      if waist.shape != (3,) or not np.isfinite(waist).all():
        raise ValueError(f"{nm}: expected three finite waist encoder readings at exposure")
    rays = P.pixel_rays(K, "cpu")
    mc, mp = P.color_masks(rgb[None], seg)
    wq = torch.tensor(meta.get("waist_q", [0.0, 0.0, 0.0]), dtype=torch.float32)[None]
    fr = {}
    objects = []
    for key, m, band in (("cube", mc, CUBE_BAND), ("plate", mp, PLATE_BAND)):
      c, _, ok = P.masked_centroid_optical(dep[None], m, rays, MIN_PX, band=band)
      pel = P.optical_to_pelvis(c, wq, cam_R, cam_p)[0]
      if a.sequence:
        objects.append((pel[None], ok))
      fr[key] = {"detected": bool(ok[0]), "pelvis_xyz": [round(float(x), 4) for x in pel], "mask_px": int(m.sum())}
      if f"{key}_pelvis" in meta and ok[0]:
        fr[key]["error_vs_tape_m"] = round(float(np.linalg.norm(pel.numpy() - np.array(meta[f"{key}_pelvis"]))), 4)
    if a.sequence:
      frames.append((capture, arrival, objects))
    # reference blobs from loose thresholds (largest connected blob) -> real colour statistics
    h, s, v = (t.numpy() for t in P.rgb_to_hsv(rgb))
    hh = np.where(h > 180, h - 360, h)
    red_win = (np.abs(hh) <= seg.red_hue + 10) & (v >= 0.08)
    blue_win = (h >= seg.blue_hue[0] - 10) & (h <= seg.blue_hue[1] + 10) & (v >= 0.08)
    ref_c = grow(mc[0].numpy(), red_win & (s >= 0.12))  # seeded by the current masks, grown into weak pixels
    ref_p = grow(mp[0].numpy(), blue_win & (s >= 0.12))
    fr["cube_colour"], fr["plate_colour"] = hsv_stats(h, s, v, ref_c), hsv_stats(h, s, v, ref_p)
    for key, m, ref in (("cube", mc[0].numpy(), ref_c), ("plate", mp[0].numpy(), ref_p)):
      if ref.sum():
        fr[key]["recall_vs_grown_object"] = round(float((m & ref).sum() / ref.sum()), 3)
        fr[key]["mask_px_outside_blob"] = int((m & ~ndimage.binary_dilation(ref, iterations=2)).sum())
    cube_px.append((hh[ref_c], s[ref_c]))
    plate_px.append((h[ref_p], s[ref_p]))
    far_c, far_p = ~ndimage.binary_dilation(ref_c, iterations=3), ~ndimage.binary_dilation(ref_p, iterations=3)
    bg_red.append(s[(np.abs(hh) <= seg.red_hue) & (v >= seg.v_min) & far_c])  # other things inside the cube's hue window
    bg_blue.append(s[(h >= seg.blue_hue[0]) & (h <= seg.blue_hue[1]) & (v >= seg.v_min) & far_p])
    report["frames"][nm] = fr
    img = rgb.clamp(0, 255).byte().numpy()
    mm = np.zeros_like(img)
    mm[mc[0].numpy()] = (255, 0, 0)
    mm[mp[0].numpy()] = (0, 80, 255)
    rr = np.zeros_like(img)
    rr[ref_c] = (255, 120, 120)
    rr[ref_p] = (120, 160, 255)
    tiles.append(np.concatenate([img, mm, rr], 1))
  iio.imwrite(out / "masks.png", np.concatenate(tiles, 0))
  # threshold suggestion: hue windows cover the objects' p1..p99 with margin; s_min sits between the objects' p5
  # saturation and the strongest same-hue background (other red/blue things in view)
  ch = np.concatenate([x[0] for x in cube_px]) if cube_px else np.zeros(0)
  cs = np.concatenate([x[1] for x in cube_px]) if cube_px else np.zeros(0)
  ph = np.concatenate([x[0] for x in plate_px]) if plate_px else np.zeros(0)
  ps = np.concatenate([x[1] for x in plate_px]) if plate_px else np.zeros(0)
  sug = dataclasses.asdict(seg)
  if len(ch) > 20 and len(ph) > 20:
    br, bb = np.concatenate(bg_red), np.concatenate(bg_blue)
    obj_s5 = min(np.percentile(cs, 5), np.percentile(ps, 5))
    bg_s = max(np.percentile(br, 99.5) if len(br) else 0.0, np.percentile(bb, 99.5) if len(bb) else 0.0)
    sug["red_hue"] = round(float(min(40.0, max(np.abs(np.percentile(ch, [1, 99]))) + 5)), 1)
    sug["blue_hue"] = (round(float(max(170.0, np.percentile(ph, 1) - 5)), 1), round(float(min(280.0, np.percentile(ph, 99) + 5)), 1))
    obj_s50 = min(np.percentile(cs, 50), np.percentile(ps, 50))
    s_new = 0.5 * (obj_s5 + bg_s) if bg_s < obj_s5 else min(bg_s + 0.03, obj_s50 - 0.05)  # overlap: stay above the background
    sug["s_min"] = round(float(np.clip(s_new, 0.15, 0.6)), 3)
    report["threshold_note"] = (f"objects' 5th-percentile saturation {obj_s5:.2f}, strongest same-hue background "
                                f"{bg_s:.2f}" + ("" if bg_s < obj_s5 else " -> OVERLAP: remove the red/blue things from view or use stronger colours"))
  report["current_seg"] = dataclasses.asdict(seg)
  if a.sequence:
    report["sequence"] = replay_sequence(frames)
  report["suggested_seg"] = sug
  (out / "report.json").write_text(json.dumps(report, indent=1))
  if a.write_seg:
    Path(a.write_seg).write_text(json.dumps(sug, indent=1))
  det = {k: np.mean([f[k]["detected"] for f in report["frames"].values()]) for k in ("cube", "plate")}
  print(f"{len(names)} frames: cube detected {100 * det['cube']:.0f}%, plate {100 * det['plate']:.0f}%")
  errs = [f[k]["error_vs_tape_m"] for f in report["frames"].values() for k in ("cube", "plate") if "error_vs_tape_m" in f[k]]
  if errs:
    print(f"position error vs tape: mean {100 * np.mean(errs):.1f} cm, max {100 * np.max(errs):.1f} cm")
  print("current thresholds:", report["current_seg"])
  print("suggested:", sug, "|", report.get("threshold_note", "not enough object pixels for a suggestion"))
  print("wrote", out / "masks.png", out / "report.json")


if __name__ == "__main__":
  main()
