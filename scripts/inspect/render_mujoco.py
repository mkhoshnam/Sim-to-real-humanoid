"""Goal A: raw MuJoCo frames for the jobs of ``world.py`` (all views of each scene), without sensor effects.

The lamp reflection is computed here from the mirror geometry (the classic renderer has no real reflections of this kind).

  uv run python scripts/inspect/render_mujoco.py --split hdev --workers 16
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ["OMP_NUM_THREADS"] = "1"
from g1pp.video import use_cpu_gl  # noqa: E402

use_cpu_gl()

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

OUT = HERE.parents[1] / "output/inspect/render"


def model_xml(job: dict, W: int, H: int, fovy: float) -> str:
  sc = job["scene"]
  a, df, ld = sc["ambient"], sc["diffuse"], sc["light_dir"]
  assets, geoms = [], []
  for i, m in enumerate(job["meshes"]):
    name = m["name"]
    flat = lambda rows: " ".join(f"{x:.6g}" for row in rows for x in row)  # noqa: E731
    tc = ""
    if m["tex"]:
      tc = f' texcoord="{flat([(u, 1 - v) for u, v in m["uv"]])}"'
      assets.append(f'<texture name="t{i}" type="2d" file="{m["tex"]}"/><material name="m{i}" texture="t{i}" '
                    'specular="0" shininess="0"/>')
    assets.append(f'<mesh name="{name}" inertia="shell" vertex="{flat(m["verts"])}" face="{flat(m["faces"])}"{tc}/>')
    look = f'material="m{i}"' if m["tex"] else f'rgba="{m["rgb"][0]:.3f} {m["rgb"][1]:.3f} {m["rgb"][2]:.3f} 1"'
    geoms.append(f'<geom type="mesh" mesh="{name}" {look}/>')
  return f"""<mujoco>
<visual><global offwidth="{W}" offheight="{H}"/><headlight ambient="{a} {a} {a}" diffuse="0.15 0.15 0.15" specular="0 0 0"/>
<map znear="0.01" zfar="30"/><quality offsamples="4"/></visual>
<asset>{''.join(assets)}</asset>
<worldbody><light directional="true" dir="{ld[0]} {ld[1]} {ld[2]}" diffuse="{df} {df} {df}" specular="0 0 0" castshadow="false"/>
<geom type="plane" size="5 5 0.1" rgba="0.35 0.33 0.3 1"/>
{''.join(geoms)}
<camera name="cam" pos="0 0 1" fovy="{fovy}"/></worldbody></mujoco>"""


def glare(rgb, job, pos, R, S, W_):
  """Mirror reflection of the lamp in the dial cover, seen from this viewpoint."""
  sc = job["scene"]
  c, _, _, n = W_.frame_of(sc)
  lamp = np.array(job["lamp"])
  P0 = c + 0.002 * n
  mir = pos - 2 * ((pos - P0) @ n) * n
  t = ((P0 - mir) @ n) / ((lamp - mir) @ n)
  P = mir + t * (lamp - mir)
  if not (0 < t < 1 and np.linalg.norm(P - P0) < 1.7 * sc["radius"]):
    return rgb
  p = (P - pos) @ R
  u, v = S.W / 2 + S.F * p[0] / -p[2], S.H / 2 - S.F * p[1] / -p[2]
  sig = S.F * sc["glare_size"] / -p[2]
  yy, xx = np.mgrid[0:S.H, 0:S.W]
  blob = np.exp(-0.5 * (((xx - u) ** 2 + (yy - v) ** 2) / sig**2) ** 2)
  return np.clip(rgb.astype(np.float32) + 330.0 * blob[..., None], 0, 255).astype(np.uint8)


def render_job(args):
  folder, out = args
  import mujoco
  import scene as S
  import world as W_

  job = json.loads((folder / "scene.json").read_text())
  out.mkdir(parents=True, exist_ok=True)
  assets = {m["tex"]: (folder / m["tex"]).read_bytes() for m in job["meshes"] if m["tex"]}
  m = mujoco.MjModel.from_xml_string(model_xml(job, S.W, S.H, S.FOVY), assets)
  d = mujoco.MjData(m)
  ren = mujoco.Renderer(m, S.H, S.W)
  cid = m.camera("cam").id
  for name, v in job["views"].items():
    pos, R = np.array(v["pos"]), np.array(v["R"])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    m.cam_pos[cid], m.cam_quat[cid] = pos, q
    mujoco.mj_forward(m, d)
    ren.update_scene(d, camera="cam")
    rgb = ren.render().copy()
    ren.enable_depth_rendering()
    ren.update_scene(d, camera="cam")
    depth = ren.render().astype(np.float32).copy()
    ren.disable_depth_rendering()
    if job["scene"]["glare"]:
      rgb = glare(rgb, job, pos, R, S, W_)
    Image.fromarray(rgb).save(out / f"{name}.png", compress_level=1)
    mm = np.where(depth < 20, np.round(depth * 1000), 0).astype(np.uint16)
    Image.fromarray(mm).save(out / f"{name}_d.png", compress_level=1)
  ren.close()
  (out / "done").touch()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--split", required=True)
  ap.add_argument("--workers", type=int, default=16)
  a = ap.parse_args()
  jobs = sorted((OUT / "jobs" / a.split).iterdir())
  todo = [(j, OUT / "mujoco" / a.split / j.name) for j in jobs]
  todo = [(j, o) for j, o in todo if not (o / "done").exists()]
  with mp.get_context("spawn").Pool(a.workers) as pool:
    for i, _ in enumerate(pool.imap_unordered(render_job, todo)):
      if i % 50 == 49:
        print(i + 1, "of", len(todo), flush=True)
  print("rendered", len(todo))


if __name__ == "__main__":
  main()
