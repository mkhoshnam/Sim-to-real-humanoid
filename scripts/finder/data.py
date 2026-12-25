"""Pictures for training the finder (step 57): cluttered random rooms with switch plates, dials and look-alikes.

World side. The training answer of each picture is computed from the true positions of the scene (approved by the user
on 25 Dec for the finder only). Camera errors are added later, in ``train.py`` / ``eval.py``, not here.

  MUJOCO_GL=egl uv run python scripts/finder/data.py --first 0 --scenes 15000 --workers 24 --out output/finder/data/train
"""

from __future__ import annotations

import argparse
import io
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts/inspect"))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["LP_NUM_THREADS"] = "1"  # the software renderer: one thread per worker (shared machine)
from g1pp.video import use_cpu_gl  # noqa: E402

use_cpu_gl()

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

W, H, FOVY = 256, 144, 42.0  # the head camera's field of view at the walking task's picture size
FX = 0.5 * H / math.tan(0.5 * math.radians(FOVY))
CX, CY = 0.5 * W - 0.5, 0.5 * H - 0.5
VIEWS = 4
N_FACES, N_TEX = 240, 40


# ------------------------------------------------------------------------------------------------ textures


def png(arr: np.ndarray) -> bytes:
  b = io.BytesIO()
  Image.fromarray(arr).save(b, format="png", compress_level=1)
  return b.getvalue()


def noise_texture(seed: int, size: int = 128) -> bytes:
  r = np.random.default_rng(90000 + seed)
  base = r.uniform(30, 220) + r.uniform(-18, 18, 3) if r.random() < 0.75 else r.uniform(20, 235, 3)
  out = np.zeros((size, size, 3)) + base
  for cells, amp in ((4, 60), (16, 35), (64, 25)):
    n = r.uniform(-1, 1, (cells, cells)) * amp * r.uniform(0.2, 1.0)
    out += np.asarray(Image.fromarray(n.astype(np.float32), mode="F").resize((size, size), Image.BICUBIC))[..., None]
    out += np.asarray(Image.fromarray((r.uniform(-1, 1, (cells, cells)) * amp * 0.3).astype(np.float32), mode="F")
                      .resize((size, size), Image.NEAREST))[..., None] * r.uniform(-1, 1, 3)
  if r.random() < 0.4:  # stripes / tiles / posters
    for _ in range(int(r.integers(2, 14))):
      x, y = r.integers(0, size, 2)
      w, h = r.integers(3, size // 2, 2)
      out[y:y + h, x:x + w] = r.uniform(20, 235) + r.uniform(-30, 30, 3)
  return png(out.clip(0, 255).astype(np.uint8))


def dial_faces() -> list[bytes]:
  import world as W_  # the step-45 gauge faces (random ticks, numbers, colours, dirt)

  out = []
  for i in range(N_FACES):
    sc = W_.sample(700000 + i, True)
    out.append(png(np.asarray(W_.face_png(sc, 768).convert("RGB").resize((192, 192), Image.LANCZOS))))
  return out


# ------------------------------------------------------------------------------------------------ scene


def rot(axis: int, a: float) -> np.ndarray:
  c, s = math.cos(a), math.sin(a)
  i, j = [(1, 2), (2, 0), (0, 1)][axis]
  m = np.eye(3)
  m[i, i], m[j, j], m[i, j], m[j, i] = c, c, -s, s
  return m


def quat(m: np.ndarray) -> str:
  import mujoco

  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, np.asarray(m, dtype=np.float64).flatten())
  return " ".join(f"{x:.5f}" for x in q)


def vec(v) -> str:
  return " ".join(f"{float(x):.5f}" for x in v)


def camera_pose(r, pos=None, pitch=None, yaw=None, roll=None):
  """(position, optical frame columns right / down / forward in the world)."""
  pos = np.array((0.0, 0.0, r.uniform(1.0, 1.45))) if pos is None else pos
  if pitch is None:
    pitch = math.radians(float(r.uniform(-8, 72)) if r.random() < 0.3 else float(r.uniform(18, 55)))
  yaw = 0.0 if yaw is None else yaw
  roll = math.radians(float(r.normal(0, 4))) if roll is None else roll
  fwd = np.array((math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch)))
  right = np.cross(fwd, (0, 0, 1.0))
  right /= np.linalg.norm(right)
  down = np.cross(fwd, right)
  R = np.stack((right, down, fwd), axis=1) @ rot(2, roll)
  return pos, R


def along(pos, R, u, v, d):
  ray = R @ np.array(((u - CX) / FX, (v - CY) / FX, 1.0))
  return pos + d * ray / np.linalg.norm(ray), ray / np.linalg.norm(ray)


def place(r, pos, R):
  """A point seen by the camera, above the floor."""
  for _ in range(40):
    u, v = r.uniform(8, W - 8), r.uniform(8, H - 8)
    d = math.exp(r.uniform(math.log(0.3), math.log(3.0)))
    p, _ = along(pos, R, u, v, d)
    if p[2] > 0.25:
      return p
  return None


def facing(r, p, pos) -> np.ndarray:
  """Columns: right (as seen by the viewer), up, normal towards the viewer (roughly upright surface)."""
  to = pos - p
  yaw = math.atan2(to[1], to[0]) + math.radians(float(r.uniform(-60, 60)))
  pitch = math.radians(float(r.normal(0, 8)))
  n = np.array((math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)))
  up = np.array((0.0, 0.0, 1.0)) - n[2] * n
  up /= np.linalg.norm(up)
  return np.stack((np.cross(up, n), up, n), axis=1)


def yellowish(r) -> np.ndarray:
  return np.array((r.uniform(0.7, 1.0), r.uniform(0.55, 0.85), r.uniform(0.0, 0.18))) * r.uniform(0.6, 1.0)


def muted(r) -> np.ndarray:
  """Colours of an industrial room: mostly greys and dull tones, sometimes anything, often something yellow."""
  u = r.random()
  if u < 0.2:
    return yellowish(r)
  if u < 0.75:
    return np.clip(r.uniform(0.08, 0.9) + r.uniform(-0.1, 0.1, 3), 0, 1)
  return r.uniform(0.05, 0.95, 3)


def disc_mesh(name: str, n: int = 40) -> str:
  a = np.linspace(0, 2 * np.pi, n, endpoint=False)
  xy = np.stack((np.cos(a), np.sin(a)), 1)
  verts = np.concatenate((np.zeros((1, 2)), xy))
  verts3 = " ".join(f"{x:.4f} {y:.4f} {0.0005 if i == 0 else 0}" for i, (x, y) in enumerate(verts))  # not flat: MuJoCo
  uv = " ".join(f"{0.5 + 0.5 * x:.4f} {0.5 - 0.5 * y:.4f}" for x, y in verts)
  faces = " ".join(f"0 {1 + i} {1 + (i + 1) % n}" for i in range(n))
  return (f'<mesh name="{name}" inertia="shell" vertex="{verts3}" texcoord="{uv}" face="{faces}"/>')


def scene(seed: int, faces: list[bytes], texes: list[bytes], buttons: bool = False):
  r = np.random.default_rng(seed)
  cam0 = camera_pose(r)
  pos, R = cam0
  assets, bodies, files, targets = [], [], {}, []

  def texture(i: int) -> str:
    name = f"t{i}"
    if name + ".png" not in files:
      files[name + ".png"] = texes[i]
      rep = float(r.uniform(0.5, 6))
      assets.append(f'<texture name="{name}" type="2d" file="{name}.png"/><material name="{name}" texture="{name}" '
                    f'texrepeat="{rep:.2f} {rep:.2f}" specular="{r.uniform(0, 0.5):.2f}" shininess="0.2"/>')
    return name

  def geom(kind, size, p, m=np.eye(3), rgb=None, mat=None, extra=""):
    look = f'material="{mat}"' if mat else f'rgba="{vec(np.clip(rgb, 0, 1))} 1"'
    bodies.append(f'<geom type="{kind}" size="{vec(size)}" pos="{vec(p)}" quat="{quat(m)}" {look} {extra}/>')

  geom("plane", (8, 8, 0.1), (0, 0, 0), mat=texture(int(r.integers(N_TEX))))
  for _ in range(int(r.integers(1, 4))):  # walls further away
    a = float(r.uniform(-1.0, 1.0))
    d = float(r.uniform(2.0, 5.0))
    m = rot(2, a)
    mat = texture(int(r.integers(N_TEX))) if r.random() < 0.6 else None
    geom("box", (0.05, float(r.uniform(0.5, 3)), float(r.uniform(0.6, 2))), (d * math.cos(a), d * math.sin(a), 1.0), m,
         rgb=muted(r), mat=mat)

  def panel(p, F, half_w, half_h, behind):
    c = p - behind * F[:, 2] + F[:, 0] * r.uniform(-0.6, 0.6) * half_w + F[:, 1] * r.uniform(-0.6, 0.6) * half_h
    grey = float(r.uniform(0.15, 0.95))
    tint = grey + r.uniform(-0.12, 0.12, 3)
    mat = texture(int(r.integers(N_TEX))) if r.random() < 0.15 else None
    geom("box", (half_w, half_h, 0.01), c, F, rgb=tint, mat=mat)

  # push buttons with a lamp above (step 63; only in --buttons pictures, so the finder's own pictures stay the same)
  if buttons:
    for _ in range(int(r.choice((0, 1, 2), p=(0.15, 0.75, 0.1)))):
      p = place(r, pos, R)
      if p is None or any(np.linalg.norm(p - t[1]) < 0.25 for t in targets):
        continue
      F = facing(r, p, pos)
      n, up = F[:, 2], F[:, 1]
      rad = 0.025 * float(r.uniform(0.85, 1.15))
      red = (r.uniform(0.6, 1.0), r.uniform(0.0, 0.12), r.uniform(0.0, 0.12)) if r.random() < 0.85 else r.uniform(0, 1, 3)
      grey = float(r.uniform(0.15, 0.95))
      geom("box", (float(r.uniform(0.15, 0.6)), float(r.uniform(0.12, 0.5)), 0.01), p - 0.042 * n, F,
           rgb=grey + r.uniform(-0.12, 0.12, 3))
      g = float(r.uniform(0.2, 0.8))
      geom("cylinder", (rad * 1.4, 0.004), p - 0.028 * n, F, rgb=(g, g, g))
      geom("cylinder", (rad, 0.010), p - 0.010 * n, F, rgb=np.asarray(red))
      lit = r.random() < 0.5
      lamp = p - 0.025 * n + 0.055 * float(r.uniform(0.9, 1.1)) * up
      colour = ((r.uniform(0.05, 0.3), r.uniform(0.75, 1.0), r.uniform(0.1, 0.4)) if lit
                else np.array((0.25, 0.27, 0.25)) * r.uniform(0.6, 1.4))
      geom("sphere", (0.012,), lamp, rgb=np.asarray(colour))
      targets.append(("cap", p, F, rad))
      if lit:
        targets.append(("lamp", lamp, F, 0.012))
    for _ in range(int(r.integers(0, 4))):  # other red and green things: not buttons, not lit lamps
      p = place(r, pos, R)
      if p is None or any(np.linalg.norm(p - t[1]) < 0.15 for t in targets):
        continue
      if r.random() < 0.5:
        geom("box", np.exp(r.uniform(math.log(0.01), math.log(0.08), 3)), p, facing(r, p, pos), rgb=(0.8, 0.08, 0.06))
      else:
        geom("box", np.exp(r.uniform(math.log(0.006), math.log(0.06), 3)), p, facing(r, p, pos), rgb=(0.1, 0.8, 0.2))

  # switch plates: a round plate with a dark bar lever
  for k in range(int(r.choice((0, 1, 2), p=(0.3, 0.62, 0.08)))):
    p = place(r, pos, R)
    if p is None:
      continue
    F = facing(r, p, pos)
    rad = 0.045 * float(r.uniform(0.85, 1.15))
    colour = yellowish(r) if r.random() < 0.85 else r.uniform(0.3, 1.0, 3)
    panel(p, F, float(r.uniform(0.15, 0.6)), float(r.uniform(0.12, 0.5)), 0.018)
    geom("cylinder", (rad, 0.004), p - 0.004 * F[:, 2], F, rgb=colour)
    a = math.radians(float(r.choice((-45, 45)) if r.random() < 0.7 else r.uniform(-90, 90)))
    dark = r.uniform(0.0, 0.12) + r.uniform(-0.02, 0.02, 3)
    geom("box", (rad * r.uniform(0.72, 0.92), 0.007 * r.uniform(0.8, 1.5), 0.015), p + 0.015 * F[:, 2], F @ rot(2, a),
         rgb=dark)
    targets.append(("plate", p, F, rad, a))

  # dials: bezel, textured face, needle
  for k in range(int(r.choice((0, 1, 2), p=(0.4, 0.5, 0.1)))):
    p = place(r, pos, R)
    if p is None or any(np.linalg.norm(p - t[1]) < 0.3 for t in targets):
      continue
    F = facing(r, p, pos)
    rad = float(r.uniform(0.04, 0.095))
    g = float(r.uniform(0.04, 0.85))
    panel(p, F, float(r.uniform(0.15, 0.6)), float(r.uniform(0.12, 0.5)), 0.035)
    geom("cylinder", (rad * r.uniform(1.06, 1.2), 0.012), p - 0.013 * F[:, 2], F, rgb=(g, g, g))
    i = int(r.integers(N_FACES))
    files.setdefault(f"f{i}.png", faces[i])
    assets.append(f'<texture name="face{k}" type="2d" file="f{i}.png"/><material name="face{k}" texture="face{k}" '
                  f'specular="0" shininess="0"/>')
    assets.append(disc_mesh(f"disc{k}").replace("<mesh ", f'<mesh scale="{rad:.4f} {rad:.4f} 1" ', 1))
    bodies.append(f'<geom type="mesh" mesh="disc{k}" pos="{vec(p)}" quat="{quat(F)}" material="face{k}"/>')
    a = float(r.uniform(0, 2 * math.pi))
    Rn = F @ rot(2, a)
    needle = (0.05, 0.05, 0.05) if r.random() < 0.65 else (0.75, 0.08, 0.05)
    geom("box", (rad * 0.4, rad * 0.025, 0.001), p + Rn[:, 0] * rad * 0.3 + 0.003 * F[:, 2], Rn, rgb=needle)
    targets.append(("dial", p, F, rad))

  # clutter, including things that look a bit like the targets
  for _ in range(int(r.integers(2, 19))):
    p = place(r, pos, R)
    if p is None:
      continue
    if any(np.linalg.norm(p - t[1]) < t[3] + 0.08 for t in targets):
      continue
    colour = muted(r)
    mat = texture(int(r.integers(N_TEX))) if r.random() < 0.2 else None
    kind = str(r.choice(("box", "sphere", "cylinder", "capsule", "ellipsoid", "disc"), p=(0.3, 0.1, 0.15, 0.15, 0.1, 0.2)))
    m = rot(2, float(r.uniform(0, 6.3))) @ rot(1, float(r.uniform(0, 6.3))) @ rot(0, float(r.uniform(0, 6.3)))
    if kind == "disc":  # a plain round sticker, lid or lamp facing the robot: not a target
      geom("cylinder", (float(r.uniform(0.015, 0.09)), 0.004), p, facing(r, p, pos), rgb=colour)
    elif kind == "box":
      geom("box", np.exp(r.uniform(math.log(0.006), math.log(0.11), 3)), p, m, rgb=colour, mat=mat)
    elif kind == "ellipsoid":
      geom("ellipsoid", r.uniform(0.008, 0.07, 3), p, m, rgb=colour, mat=mat)
    elif kind == "sphere":
      geom("sphere", (float(r.uniform(0.008, 0.05)),), p, rgb=colour, mat=mat)
    else:
      geom(kind, (float(r.uniform(0.005, 0.035)), float(r.uniform(0.02, 0.2))), p, m, rgb=colour, mat=mat)

  amb = float(r.uniform(0.15, 0.6))
  lights = []
  for i in range(int(r.integers(1, 4))):
    d = np.array((r.uniform(-0.3, 1.0), r.uniform(-1, 1), r.uniform(-1, -0.15)))
    c = float(r.uniform(0.15, 0.7)) / (1 + 0.6 * i)
    tint = np.clip(c * (1 + r.uniform(-0.15, 0.15, 3)), 0, 1)
    lights.append(f'<light directional="true" dir="{vec(d)}" diffuse="{vec(tint)}" specular="0.2 0.2 0.2" '
                  f'castshadow="{"true" if i == 0 else "false"}"/>')
  sky1, sky2 = muted(r), muted(r)
  assets.append(f'<texture name="sky" type="skybox" builtin="gradient" rgb1="{vec(sky1)}" rgb2="{vec(sky2)}" '
                'width="64" height="384"/>')
  xml = f"""<mujoco>
<visual><global offwidth="{W}" offheight="{H}"/><headlight ambient="{amb} {amb} {amb}" diffuse="0.12 0.12 0.12"
specular="0 0 0"/><map znear="0.01" zfar="30"/><quality offsamples="4" shadowsize="2048"/></visual>
<asset>{''.join(assets)}</asset>
<worldbody>{''.join(lights)}{''.join(bodies)}<camera name="cam" pos="0 0 1" fovy="{FOVY}"/></worldbody></mujoco>"""
  views = [cam0]
  if targets:
    pitch = math.asin(-R[2, 2])
    for _ in range(VIEWS - 1):  # the camera a little elsewhere, as from a walking or leaning robot
      views.append(camera_pose(r, pos + r.normal(0, (0.08, 0.08, 0.05)), pitch + math.radians(float(r.normal(0, 7))),
                               math.radians(float(r.normal(0, 9)))))
  return xml, files, targets, views


CLASS_OF = {"plate": 1, "dial": 2}
BUTTON_CLASS_OF = {"cap": 1, "lamp": 2}


def label(depth: np.ndarray, targets, pos, R, classes=CLASS_OF) -> np.ndarray:
  """0 nothing, else the class (switch plate / dial face, or button cap / lit lamp): the pixels whose ray meets the true
  disc (sphere for a lamp) and whose depth agrees with it."""
  v, u = np.mgrid[0:H, 0:W]
  rays = np.stack(((u - CX) / FX, (v - CY) / FX, np.ones((H, W))), axis=-1)
  out = np.zeros((H, W), np.uint8)
  for kind, p, F, rad, *_ in targets:
    if kind not in classes:
      continue
    c = R.T @ (p - pos)
    if kind == "lamp":
      a2, b = (rays**2).sum(-1), rays @ c
      disc = b**2 - a2 * (c @ c - rad**2)
      t = (b - np.sqrt(np.maximum(disc, 0))) / a2
      out[(disc > 0) & (np.abs(depth - t) < 0.01)] = classes[kind]
      continue
    n = R.T @ F[:, 2]
    den = rays @ n
    if float(n @ c) >= 0:  # seen from behind
      continue
    with np.errstate(divide="ignore", invalid="ignore"):
      t = (c @ n) / den
    hit = rays * t[..., None]
    inside = (t > 0.1) & (np.linalg.norm(hit - c, axis=-1) < rad)
    front, back = (0.045, 0.012) if kind == "plate" else (0.012, 0.012)  # the lever stands out of the plate
    vis = inside & (depth > hit[..., 2] - front) & (depth < hit[..., 2] + back)
    out[vis] = classes[kind]
  return out


def lever_truth(depth: np.ndarray, p, F, rad, a, pos, R) -> tuple[float, float]:
  """(angle in radians, share of the lever's top the camera can see)."""
  along_bar = F @ np.array((math.cos(a), math.sin(a), 0.0))
  pts = p + 0.030 * F[:, 2] + np.linspace(-0.75, 0.75, 16)[:, None] * rad * along_bar
  c = (pts - pos) @ R
  u = np.round(FX * c[:, 0] / c[:, 2] + CX).astype(int)
  v = np.round(FX * c[:, 1] / c[:, 2] + CY).astype(int)
  ok = (c[:, 2] > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
  seen = ok.copy()
  seen[ok] = np.abs(depth[v[ok], u[ok]] - c[ok, 2]) < 0.015
  return a, float(seen.mean())


def work(job):
  first, count, out, faces, texes, buttons = job
  import mujoco

  rgbs, depths, masks, info, levers, ups = [], [], [], [], [], []
  for seed in range(first, first + count):
    xml, files, targets, views = scene(seed, faces, texes, buttons)
    m = mujoco.MjModel.from_xml_string(xml, files)
    d = mujoco.MjData(m)
    ren = mujoco.Renderer(m, H, W)
    cid = m.camera("cam").id
    for pos, R in views:
      q = np.zeros(4)
      mujoco.mju_mat2Quat(q, (R @ np.diag((1.0, -1.0, -1.0))).flatten())  # MuJoCo cameras look along -z, y up
      m.cam_pos[cid], m.cam_quat[cid] = pos, q
      mujoco.mj_forward(m, d)
      ren.update_scene(d, camera="cam")
      rgb = ren.render().copy()
      ren.enable_depth_rendering()
      ren.update_scene(d, camera="cam")
      depth = ren.render().astype(np.float32).copy()
      ren.disable_depth_rendering()
      mask = label(depth, targets, pos, R, BUTTON_CLASS_OF if buttons else CLASS_OF)
      rgbs.append(rgb)
      depths.append(np.where(depth < 20, np.round(depth * 1000), 0).astype(np.uint16))
      masks.append(mask)
      # scoring only: true centres in the camera frame
      classes = BUTTON_CLASS_OF if buttons else CLASS_OF
      truth = np.full((4, 4), np.nan, np.float32)
      for i, (kind, p, F, rad, *_) in enumerate([t for t in targets if t[0] in classes][:4]):
        truth[i] = (classes[kind], *(R.T @ (p - pos)))
      info.append(truth)
      lever = np.full((4, 5), np.nan, np.float32)  # plate centre (camera frame), angle, share of the lever seen
      for i, t in enumerate([t for t in targets if t[0] == "plate"][:4]):
        lever[i] = (*(R.T @ (t[1] - pos)), *lever_truth(depth, t[1], t[2], t[3], t[4], pos, R))
      levers.append(lever)
      ups.append(R.T @ np.array((0.0, 0.0, 1.0)))  # "up" in the camera frame (on the robot: from the IMU)
    ren.close()
  np.savez_compressed(out, rgb=np.stack(rgbs), depth=np.stack(depths), mask=np.stack(masks), truth=np.stack(info),
                      lever=np.stack(levers), up=np.stack(ups).astype(np.float32))
  return len(rgbs)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--first", type=int, default=0)
  ap.add_argument("--scenes", type=int, default=15000)
  ap.add_argument("--workers", type=int, default=24)
  ap.add_argument("--per_file", type=int, default=250, help="scenes per file")
  ap.add_argument("--out", default="output/finder/data/train")
  ap.add_argument("--buttons", action="store_true", help="rooms with push buttons and lamps; labels: cap, lit lamp")
  a = ap.parse_args()
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  faces, texes = dial_faces(), [noise_texture(i) for i in range(N_TEX)]
  jobs = [(s, min(a.per_file, a.first + a.scenes - s), out / f"{s:07d}.npz", faces, texes, a.buttons)
          for s in range(a.first, a.first + a.scenes, a.per_file)]
  total = 0
  with mp.get_context("spawn").Pool(a.workers) as pool:
    for i, n in enumerate(pool.imap_unordered(work, jobs)):
      total += n
      print(f"{i + 1}/{len(jobs)} files, {total} pictures", flush=True)


if __name__ == "__main__":
  main()
