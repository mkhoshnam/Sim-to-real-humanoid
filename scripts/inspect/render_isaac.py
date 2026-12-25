"""Goal A: raw Isaac (RTX) frames for the jobs of ``world.py``, without sensor effects.

Same meshes, textures and camera poses as ``render_mujoco.py``; lighting and reflections are RTX's own. In glare scenes
the dial is a glossy surface and a bright sphere lamp stands at the mirror position, so the reflection is computed by the
renderer and not by a formula of ours.

  CUDA_VISIBLE_DEVICES=0 scripts/isaac/run.sh scripts/inspect/render_isaac.py --split hdev
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True)
ap.add_argument("--settle", type=int, default=6, help="rendered frames after the camera moved (no ghost of the last view)")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--views", default=None, help="comma list of view names (default: all)")
ap.add_argument("--out", default=None, help="output folder (default: output/inspect/render/isaac/<split>)")
ap.add_argument("--dome", type=float, default=450.0)
ap.add_argument("--sun", type=float, default=900.0)
ap.add_argument("--lamp", type=float, default=150000.0)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import os  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402


def _die(t, v, tb):  # Isaac keeps running after an uncaught exception; exit hard instead of hanging
  traceback.print_exception(t, v, tb)
  sys.stdout.flush()
  sys.stderr.flush()
  os._exit(1)


sys.excepthook = _die

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import torch  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.utils.math import quat_from_matrix  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "output/inspect/render"
W, H, FOVY = 1280, 720, 42.0

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 60, device="cuda:0"))
t = np.tan(np.radians(FOVY) / 2)
cam = Camera(CameraCfg(
  prim_path="/World/cam", width=W, height=H, data_types=["rgb", "distance_to_image_plane"],
  spawn=sim_utils.PinholeCameraCfg(focal_length=1.0, horizontal_aperture=2 * t * W / H, vertical_aperture=2 * t,
                                   clipping_range=(0.05, 30.0))))
stage = sim.stage
dome = UsdLux.DomeLight.Define(stage, "/World/dome")
sun = UsdLux.DistantLight.Define(stage, "/World/sun")
sun.CreateAngleAttr(2.0)
sun_xf = UsdGeom.Xformable(sun).AddOrientOp()
floor = UsdGeom.Cube.Define(stage, "/World/floor")
floor.CreateSizeAttr(1.0)
UsdGeom.Xformable(floor).AddTranslateOp().Set(Gf.Vec3d(0, 0, -2.0))  # low: the mirrored lamp is often below the panel
UsdGeom.Xformable(floor).AddScaleOp().Set(Gf.Vec3f(10, 10, 0.1))
floor.CreateDisplayColorAttr([Gf.Vec3f(0.35, 0.33, 0.3)])
sim.reset()


def material(path, rgb, rough, tex):
  mat = UsdShade.Material.Define(stage, path)
  sh = UsdShade.Shader.Define(stage, path + "/s")
  sh.CreateIdAttr("UsdPreviewSurface")
  sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
  sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
  d = sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
  if tex is None:
    # colours in the jobs are display (sRGB) values
    d.Set(Gf.Vec3f(*[float(c) ** 2.2 for c in rgb]))
  else:
    st = UsdShade.Shader.Define(stage, path + "/st")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tx = UsdShade.Shader.Define(stage, path + "/tx")
    tx.CreateIdAttr("UsdUVTexture")
    tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(tex))
    tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
    tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    d.ConnectToSource(tx.ConnectableAPI(), "rgb")
  mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
  return mat


def build(job, folder):
  stage.RemovePrim("/World/scene")
  UsdGeom.Xform.Define(stage, "/World/scene")
  sc = job["scene"]
  rng = np.random.default_rng(sc["seed"] + 17)
  gloss = float(rng.uniform(0.02, 0.08)) if sc["glare"] else float(rng.uniform(0.35, 0.9))
  for m in job["meshes"]:
    path = f"/World/scene/{m['name']}"
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in m["verts"]])
    mesh.CreateFaceVertexCountsAttr([3] * len(m["faces"]))
    mesh.CreateFaceVertexIndicesAttr([i for f in m["faces"] for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    if m["tex"]:
      pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
      pv.Set([Gf.Vec2f(*uv) for uv in m["uv"]])
    rough = gloss if m["name"] == "dial" else m["rough"]
    mat = material(path + "_mat", m["rgb"], rough, folder / m["tex"] if m["tex"] else None)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
  # ambient and directional light of the scene, in RTX units
  dome.CreateIntensityAttr(args.dome * sc["ambient"] / 0.4)
  sun.CreateIntensityAttr(args.sun * sc["diffuse"] / 0.4)
  d = np.array(sc["light_dir"], float)
  d /= np.linalg.norm(d)
  q = Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*d.tolist())).GetQuat()
  sun_xf.Set(Gf.Quatf(float(q.GetReal()), Gf.Vec3f(q.GetImaginary())))
  if sc["glare"]:
    lamp = UsdLux.SphereLight.Define(stage, "/World/scene/lamp")
    lamp.CreateRadiusAttr(float(4 * sc["glare_size"]))
    lamp.CreateIntensityAttr(args.lamp)
    lamp.CreateNormalizeAttr(False)
    UsdGeom.Xformable(lamp).AddTranslateOp().Set(Gf.Vec3d(*job["lamp"]))


jobs = sorted((BASE / "jobs" / args.split).iterdir())
if args.limit:
  jobs = jobs[: args.limit]
out_root = Path(args.out) if args.out else BASE / "isaac" / args.split
for k, folder in enumerate(jobs):
  out = out_root / folder.name
  if (out / "done").exists():
    continue
  out.mkdir(parents=True, exist_ok=True)
  job = json.loads((folder / "scene.json").read_text())
  build(job, folder)
  for _ in range(12):  # new materials and textures need a few frames to load
    sim.render()
  names = args.views.split(",") if args.views else list(job["views"])
  for name in names:
    v = job["views"][name]
    R = torch.tensor(v["R"], dtype=torch.float32)[None]
    cam.set_world_poses(torch.tensor(v["pos"], dtype=torch.float32, device=sim.device)[None],
                        quat_from_matrix(R).to(sim.device), convention="opengl")
    for _ in range(args.settle):
      sim.render()
    cam.update(1 / 60, force_recompute=True)
    rgb = cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
    depth = cam.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy()
    Image.fromarray(rgb).save(out / f"{name}.png", compress_level=1)
    mm = np.where(np.isfinite(depth) & (depth < 20), np.round(np.nan_to_num(depth, posinf=0) * 1000), 0)
    Image.fromarray(mm.astype(np.uint16)).save(out / f"{name}_d.png", compress_level=1)
  (out / "done").touch()
  if k % 10 == 0:
    print(f"[isaac] {k + 1}/{len(jobs)}", flush=True)
print("[isaac] done", flush=True)
os._exit(0)  # app.close() can hang with cameras; frames are written
