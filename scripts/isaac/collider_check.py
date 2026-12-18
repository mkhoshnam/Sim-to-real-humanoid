"""Compare collider shapes in the converted USD against the MJCF geoms (sizes + positions in the link frame).
Output: output/isaac/collider_check.txt"""

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app
sys.excepthook = lambda t, v, tb: (__import__("traceback").print_exception(t, v, tb), os._exit(1))

from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
stage = Usd.Stage.Open(str(ROOT / "assets/g1_dex3_usd/g1_dex3.usd"))
cache = UsdGeom.XformCache()
lines = []
for p in stage.Traverse(Usd.TraverseInstanceProxies()):
  if not p.HasAPI(UsdPhysics.CollisionAPI):
    continue
  # link = nearest ancestor with RigidBodyAPI
  link = p.GetParent()
  while link and not link.HasAPI(UsdPhysics.RigidBodyAPI):
    link = link.GetParent()
  M = cache.GetLocalToWorldTransform(p) * cache.GetLocalToWorldTransform(link).GetInverse()
  t = M.ExtractTranslation()
  sx = Gf.Vec3d(M[0][0], M[0][1], M[0][2]).GetLength()
  sy = Gf.Vec3d(M[1][0], M[1][1], M[1][2]).GetLength()
  sz = Gf.Vec3d(M[2][0], M[2][1], M[2][2]).GetLength()
  typ = p.GetTypeName()
  extra = ""
  if typ == "Cube":
    s = UsdGeom.Cube(p).GetSizeAttr().Get()
    extra = f"half_extents=({s/2*sx:.4f},{s/2*sy:.4f},{s/2*sz:.4f})"
  elif typ == "Capsule":
    c = UsdGeom.Capsule(p)
    extra = f"radius={c.GetRadiusAttr().Get()*sx:.4f} half_height={c.GetHeightAttr().Get()/2*sz:.4f} axis={c.GetAxisAttr().Get()}"
  elif typ == "Sphere":
    extra = f"radius={UsdGeom.Sphere(p).GetRadiusAttr().Get()*sx:.4f}"
  lines.append(f"{p.GetName():34s} link={link.GetName():26s} {typ:8s} pos=({t[0]:.4f},{t[1]:.4f},{t[2]:.4f}) {extra}")
(ROOT / "output/isaac/collider_check.txt").write_text("\n".join(lines) + "\n")
os._exit(0)
