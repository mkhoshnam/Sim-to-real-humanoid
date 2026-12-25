"""Goal A: harder gauges, described as plain triangle meshes so that MuJoCo and Isaac draw the same world.

World side only: nothing here is visible to the reader. Writes one job folder per scene (``scene.json`` + face texture);
``render_mujoco.py`` and ``render_isaac.py`` turn a job into raw colour / depth frames.

  uv run python scripts/inspect/world.py --split hdev --n 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mjlab  # noqa: F401  (loads the task packages first)
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import scene as S

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/inspect/render"
LEANS = (0.0, 10.0, 20.0, 29.0)  # deg back
MODS = {"mid": (0.0, 0.0), "rollp": (0.0, 15.0), "rolln": (0.0, -15.0), "yawp": (12.0, 0.0), "yawn": (-12.0, 0.0)}
SEEDS = {"hdev": 40000, "htest": 50000, "htest2": 51000, "easy": 32000, "easy2": 33000}
SCALES = ((225.0, 270.0), (225.0, 270.0), (225.0, 270.0), (210.0, 240.0), (180.0, 180.0))


def waist_of(lean: float, mod: str) -> tuple[float, float, float]:
  yaw, roll = MODS[mod]
  return (float(np.radians(yaw)), float(np.radians(roll)), -min(float(np.radians(lean)), 0.52))


def sample(seed: int, hard: bool) -> dict:
  """World state of one scene. ``hard=False`` gives the scenes of step 44 (same generator and seeds)."""
  rng = np.random.default_rng(seed)
  sc = S.sample_scene(rng)
  sc["spec"] = [sc["spec"].vmin, sc["spec"].vmax, sc["spec"].start_deg, sc["spec"].sweep_deg]
  sc["tilt"] = [float(x) for x in sc["tilt"]]
  sc.update(seed=seed, hard=hard, pitch=0.0, style=None)
  if not hard:
    return sc
  r = np.random.default_rng(seed + 7)
  start, sweep = SCALES[r.integers(len(SCALES))]
  sc["spec"][2:] = [start, sweep]
  sc["pitch"] = float(np.radians(r.uniform(-12, 12)))
  dark = bool(r.random() < 0.25)
  if dark:
    face = [int(x) for x in r.integers(14, 45, 1)] * 3
    ink = [int(r.integers(200, 250))] * 3
    needle = [(235, 235, 235), (240, 205, 30), (230, 70, 20)][r.choice(3, p=(0.5, 0.25, 0.25))]
  else:
    face = [int(x) for x in r.integers([205, 205, 185], [250, 250, 248])]
    ink = [int(r.integers(10, 60))] * 3
    needle = [(15, 15, 15), (190, 18, 14)][r.choice(2, p=(0.65, 0.35))]
  bez = ["black", "grey", "chrome"][r.choice(3, p=(0.5, 0.2, 0.3))]
  sc["style"] = {
    "dark": dark, "face": face, "ink": ink, "needle": [int(x) for x in needle],
    "shape": str(r.choice(["bar", "taper", "tail"])),
    "length": float(r.uniform(0.70, 0.82)), "half_width": float(r.uniform(0.018, 0.035)),
    "tail": float(r.uniform(0.20, 0.34)),
    "bezel": bez, "bezel_rgb": {"black": 15, "grey": int(r.integers(80, 130)), "chrome": int(r.integers(165, 230))}[bez],
    "bezel_width": float(r.uniform(1.06, 1.18)),
    "zones": bool(r.random() < 0.4), "set_mark": bool(r.random() < 0.2), "dirt": bool(r.random() < 0.3),
    "shade": float(r.uniform(0.15, 0.35)) if r.random() < 0.3 else 0.0,
    "majors": int(r.choice([4, 5, 6, 8, 10])), "minors": int(r.choice([2, 4, 5])),
    "text": str(r.choice(["WIKA", "DANFOSS", "ACME", "KLASS 1.6", "EN 837-1", ""])),
  }
  return sc


def face_png(sc: dict, size: int = 768) -> Image.Image:
  vmin, vmax, start, sweep = sc["spec"]
  st = sc["style"]
  r = np.random.default_rng(sc["seed"] + 11)
  face, ink = tuple(st["face"]), tuple(st["ink"])
  im = Image.new("RGB", (size, size), face)
  dr = ImageDraw.Draw(im)
  c = R = size / 2

  def pt(deg, rad):
    return (c + rad * R * np.cos(np.radians(deg)), c - rad * R * np.sin(np.radians(deg)))

  if st["zones"]:
    cuts = np.sort(r.uniform(0.4, 0.95, 2))
    for lo, hi, col in ((0.0, cuts[0], (40, 150, 60)), (cuts[0], cuts[1], (235, 190, 30)), (cuts[1], 1.0, (200, 35, 30))):
      a0, a1 = start - sweep * hi, start - sweep * lo  # counter-clockwise degrees; PIL angles run clockwise
      dr.arc([c - 0.80 * R, c - 0.80 * R, c + 0.80 * R, c + 0.80 * R], -a1, -a0, fill=col, width=int(0.07 * R))
  majors, minors = st["majors"], st["minors"]
  for i in range(majors * minors + 1):
    deg = start - sweep * i / (majors * minors)
    big = i % minors == 0
    dr.line([pt(deg, 0.78 if big else 0.83), pt(deg, 0.93)], fill=ink, width=int(size * (0.018 if big else 0.008)))
  font = ImageFont.load_default(size=int(size * 0.07))
  for i in range(majors + 1):
    deg = start - sweep * i / majors
    v = vmin + (vmax - vmin) * i / majors
    dr.text(pt(deg, 0.64), f"{v:.3g}", fill=ink, font=font, anchor="mm")
  dr.text((c, c + 0.45 * R), str(r.choice(["bar", "kPa", "deg C", "psi", "MPa"])), fill=ink, font=font, anchor="mm")
  if st["text"]:
    dr.text((c, c - 0.30 * R), st["text"], fill=ink, font=ImageFont.load_default(size=int(size * 0.05)), anchor="mm")
  if st["set_mark"]:
    deg = start - sweep * r.uniform(0.6, 0.95)
    dr.line([pt(deg, 0.66), pt(deg, 0.92)], fill=(200, 25, 20), width=int(size * 0.014))
  if st["dirt"]:
    for _ in range(int(r.integers(20, 90))):
      x, y = r.uniform(0, size, 2)
      s = r.uniform(1, 5)
      g = int(r.integers(60, 170))
      dr.ellipse([x - s, y - s, x + s, y + s], fill=(g, g - 10, g - 25))
    for _ in range(int(r.integers(0, 3))):
      a, b = r.uniform(0.1, 0.9, 2) * size, r.uniform(0.1, 0.9, 2) * size
      dr.line([tuple(a), tuple(b)], fill=(130, 125, 118), width=2)
  if st["shade"] > 0:  # a soft shadow edge across the face
    a = r.uniform(0, 2 * np.pi)
    y, x = np.mgrid[0:size, 0:size]
    ramp = np.clip(((x - c) * np.cos(a) + (y - c) * np.sin(a)) / (0.25 * R) + 0.5, 0, 1)
    arr = np.asarray(im, np.float32) * (1 - st["shade"] * ramp)[..., None]
    im = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
  return im


# ------------------------------------------------------------------------------------------------ meshes


def frame_of(sc):
  """Dial centre, right, up and the normal towards the robot (world); yaw about vertical, then pitch about right."""
  c = np.array([sc["dist"], sc["side"], sc["height"]])
  n = np.array([-np.cos(sc["yaw"]), np.sin(sc["yaw"]), 0.0])
  up = np.array([0.0, 0.0, 1.0])
  right = np.cross(up, n)
  p = sc["pitch"]
  n, up = np.cos(p) * n + np.sin(p) * up, np.cos(p) * up - np.sin(p) * n
  return c, right, up, n


class Meshes:
  def __init__(self, sc):
    self.c, self.right, self.up, self.n = frame_of(sc)
    self.items = []

  def world(self, x, y, z):
    """Panel coordinates (right, up, towards the robot) -> world."""
    return self.c + np.multiply.outer(x, self.right) + np.multiply.outer(y, self.up) + np.multiply.outer(z, self.n)

  def prism(self, name, outline, z0, z1, rgb, rough=0.9, tex=None, tex_radius=None):
    """Extrude a convex outline (N,2 in panel right/up, counter-clockwise seen from the robot) from z0 to z1."""
    outline = np.asarray(outline, float)
    k = len(outline)
    front = self.world(outline[:, 0], outline[:, 1], np.full(k, z1))
    back = self.world(outline[:, 0], outline[:, 1], np.full(k, z0))
    verts = np.concatenate((front, back))
    faces = [(0, i, i + 1) for i in range(1, k - 1)]
    faces += [(k, k + i + 1, k + i) for i in range(1, k - 1)]
    for i in range(k):
      j = (i + 1) % k
      faces += [(i, k + i, k + j), (i, k + j, j)]
    m = {"name": name, "verts": verts.round(6).tolist(), "faces": faces, "rgb": [float(x) / 255 for x in rgb],
         "rough": rough, "tex": tex}
    if tex:
      uv = 0.5 + 0.5 * outline / tex_radius  # u to the right, v up (bottom-left origin)
      m["uv"] = np.concatenate((uv, uv)).round(6).tolist()
    self.items.append(m)

  def disc(self, name, centre, radius, z0, z1, rgb, **kw):
    a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    out = np.asarray(centre, float) + radius * np.stack((np.cos(a), np.sin(a)), 1)
    self.prism(name, out, z0, z1, rgb, **kw)

  def box(self, name, centre, half, z0, z1, rgb, **kw):
    x, y = centre
    w, h = half
    self.prism(name, [(x - w, y - h), (x + w, y - h), (x + w, y + h), (x - w, y + h)], z0, z1, rgb, **kw)


def build(sc: dict, tex_name: str) -> list:
  r = np.random.default_rng(sc["seed"] + 13)
  R = sc["radius"]
  vmin, vmax, start, sweep = sc["spec"]
  M = Meshes(sc)
  st = sc["style"]
  p = sc["panel"]
  M.box("panel", (0, 0), (0.55, 0.45), -0.04, -0.02, (p, p, min(p * 1.03, 255)))
  if st is None:
    bezel_rgb, bez_w = (15, 15, 18), 1.12
    needle_rgb, shape = ((190, 15, 13) if sc["needle_red"] else (13, 13, 13)), "bar"
    length, hw, tail = 0.78, 0.026, 0.14
  else:
    g = st["bezel_rgb"]
    bezel_rgb, bez_w = (g, g, g), st["bezel_width"]
    needle_rgb, shape, length, hw = st["needle"], st["shape"], st["length"], st["half_width"]
    tail = st["tail"] if shape == "tail" else 0.10
  M.disc("bezel", (0, 0), R * bez_w, -0.02, -0.0005, bezel_rgb, rough=0.4 if st and st["bezel"] == "chrome" else 0.7)
  M.disc("dial", (0, 0), R, -0.001, 0.001, (255, 255, 255), tex=tex_name, tex_radius=R)
  th = np.radians(start - sweep * (sc["value"] - vmin) / (vmax - vmin))
  d = np.array([np.cos(th), np.sin(th)])
  side = np.array([-d[1], d[0]])

  def needle_part(name, a, b, wa, wb):  # from a*R to b*R along the needle, half widths wa*R and wb*R
    out = [d * a * R - side * wa * R, d * b * R - side * wb * R, d * b * R + side * wb * R, d * a * R + side * wa * R]
    M.prism(name, out, 0.0032, 0.0048, needle_rgb, rough=0.6)

  if shape == "taper":
    needle_part("needle", -0.10, length, hw * 1.4, 0.006)
  else:
    needle_part("needle", -tail if shape != "tail" else -0.08, length, hw, hw)
    if shape == "tail":
      needle_part("counter", -tail, -0.08, hw * 2.4, hw * 1.6)
  M.disc("hub", (0, 0), 0.075 * R, 0.001, 0.0065, (30, 30, 30) if not (st and st["dark"]) else (90, 90, 90))
  for i, (du, dv, rad, col) in enumerate(sc["lamps"]):
    if np.hypot(du, dv) > R * bez_w + rad + 0.01:
      M.disc(f"lamp{i}", (du, dv), rad, -0.02, -0.008, [255 * x for x in col], rough=0.5)
  if sc["blank_disc"]:
    M.disc("blank", (0.24, 0.12), 0.05, -0.02, -0.008, (235, 235, 230))
  if st is not None:  # labels and a plate under the gauge
    for i in range(int(r.integers(0, 3))):
      x, y = r.uniform(-0.4, 0.4), r.uniform(-0.3, 0.3)
      if np.hypot(x, y) > R * bez_w + 0.09:
        g = int(r.integers(150, 250))
        M.box(f"label{i}", (x, y), (r.uniform(0.02, 0.06), r.uniform(0.01, 0.025)), -0.02, -0.015, (g, g, g - 30))
  return M.items


def camera_poses(rob, sc: dict) -> dict:
  views = {}
  for lean in LEANS:
    for mod in MODS:
      waist = waist_of(lean, mod)
      pos, R, Rp = rob.camera(waist, sc["tilt"])
      views[f"{int(lean)}_{mod}"] = {"waist": waist, "pos": pos.tolist(), "R": R.tolist(), "pelvis_R": Rp.tolist()}
  return views


def lamp_for(sc: dict, views: dict):
  """Lamp placed so that its mirror image lies at ``glare_at`` on the dial, seen from the first view that has the dial."""
  c, right, up, n = frame_of(sc)
  name = "0_mid"
  for lean in LEANS:
    v = views[f"{int(lean)}_mid"]
    if in_view(sc, v):
      name = f"{int(lean)}_mid"
      break
  cam = np.array(views[name]["pos"])
  P = c + 0.002 * n + sc["glare_at"][0] * sc["radius"] * right + sc["glare_at"][1] * sc["radius"] * up
  v = P - cam
  refl = v - 2 * (v @ n) * n
  return (P + 1.5 * refl / np.linalg.norm(refl)).tolist()


def in_view(sc, view) -> bool:
  c, right, up, _ = frame_of(sc)
  a = np.linspace(0, 2 * np.pi, 24)
  p = (c + sc["radius"] * (np.cos(a)[:, None] * right + np.sin(a)[:, None] * up) - view["pos"]) @ np.array(view["R"])
  u, v = S.W / 2 + S.F * p[:, 0] / -p[:, 2], S.H / 2 - S.F * p[:, 1] / -p[:, 2]
  return bool((p[:, 2] < 0).all() and u.min() > 0 and u.max() < S.W and v.min() > 0 and v.max() < S.H)


def write_job(rob, seed: int, hard: bool, folder: Path):
  folder.mkdir(parents=True, exist_ok=True)
  sc = sample(seed, hard)
  tex = "face.png"
  if hard:
    face_png(sc).save(folder / tex)
  else:
    spec = S.GaugeSpec(*sc["spec"])
    (folder / tex).write_bytes(S.dial_png(spec, np.random.default_rng(sc["tex_seed"])))
  views = camera_poses(rob, sc)
  job = {"scene": sc, "views": views, "meshes": build(sc, tex), "lamp": lamp_for(sc, views),
         "visible": any(in_view(sc, views[f"{int(l)}_mid"]) for l in LEANS)}
  (folder / "scene.json").write_text(json.dumps(job))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--split", required=True, choices=list(SEEDS))
  ap.add_argument("--n", type=int, default=200)
  a = ap.parse_args()
  rob = S.Robot()
  for i in range(a.n):
    seed = SEEDS[a.split] + i
    write_job(rob, seed, not a.split.startswith("easy"), OUT / "jobs" / a.split / str(seed))
  print(f"wrote {a.n} jobs to {OUT / 'jobs' / a.split}")


if __name__ == "__main__":
  main()
