"""List joints / bodies / colliders / cameras of the converted robot USD (writes output/isaac/usd_report.txt)."""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
stage = Usd.Stage.Open(str(ROOT / "assets/g1_dex3_usd/g1_dex3.usd"))
lines = []
prims = list(stage.Traverse(Usd.TraverseInstanceProxies()))
joints = [p for p in prims if p.IsA(UsdPhysics.RevoluteJoint)]
bodies = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
colliders = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)]
cams = [p for p in prims if p.GetTypeName() == "Camera"]
lines.append(f"revolute joints {len(joints)}, rigid bodies {len(bodies)}, colliders {len(colliders)}, cameras {len(cams)}")
lines.append("joints: " + " ".join(p.GetName() for p in joints))
lines.append("bodies: " + " ".join(p.GetName() for p in bodies))
lines.append("colliders: " + " ".join(f"{p.GetName()}({p.GetTypeName()})" for p in colliders))
lines.append("cameras: " + " ".join(str(p.GetPath()) for p in cams))
lines.append("collider paths (right hand): " + " ".join(str(p.GetPath()) for p in colliders if "right_hand" in str(p.GetPath()) or "right_wrist_yaw" in str(p.GetPath())))
for p in prims:
  if p.GetName() in ("right_hand_palm_collision", "right_wrist_yaw_link", "torso_link"):
    lines.append(f"{p.GetPath()} type={p.GetTypeName()}")
out = ROOT / "output/isaac"
out.mkdir(parents=True, exist_ok=True)
(out / "usd_report.txt").write_text("\n".join(lines) + "\n")
app.close()
