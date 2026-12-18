"""Convert our exact G1+Dex3 MJCF (assets/g1_dex3/g1_dex3.xml, the training robot) to USD for Isaac Sim.

Runs with the Isaac Lab python (read-only env, nothing installed there):
  scripts/isaac/run.sh scripts/isaac/convert_robot.py
Output: assets/g1_dex3_usd/g1_dex3.usd
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("isaacsim.asset.importer.mjcf")  # not in the headless app kit by default
app.update()

from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
cfg = MjcfConverterCfg(
  asset_path=str(ROOT / "assets/g1_dex3/g1_dex3.xml"),
  usd_dir=str(ROOT / "assets/g1_dex3_usd"),
  usd_file_name="g1_dex3.usd",
  fix_base=False,
  import_sites=True,
  self_collision=False,
  make_instanceable=False,
  force_usd_conversion=True,
)
conv = MjcfConverter(cfg)
print("USD written:", conv.usd_path, flush=True)

# Fix-up: the importer marks both `worldBody` and the pelvis link as articulation roots. For a floating-base
# robot there must be exactly one root (the pelvis). Edit the layer that holds the API.
from pxr import Usd, UsdPhysics  # noqa: E402

stage = Usd.Stage.Open(conv.usd_path)
roots = [p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
print("articulation roots before:", [str(p.GetPath()) for p in roots], flush=True)
for layer in [Path(conv.usd_path).parent / "configuration" / f for f in ("g1_dex3_physics.usd", "g1_dex3_base.usd",
                                                                           "g1_dex3_robot.usd")] + [Path(conv.usd_path)]:
  if not layer.exists():
    continue
  st = Usd.Stage.Open(str(layer))
  changed = False
  for p in st.Traverse(Usd.TraverseInstanceProxies()):
    if p.HasAPI(UsdPhysics.ArticulationRootAPI) and p.GetName() == "worldBody":
      p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
      for a in ("physxArticulation:enabledSelfCollisions", "physxArticulation:solverPositionIterationCount"):
        pass
      changed = True
  if changed:
    st.GetRootLayer().Save()
    print("removed worldBody articulation root in", layer.name, flush=True)
stage = Usd.Stage.Open(conv.usd_path)
roots = [p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
print("articulation roots after:", [str(p.GetPath()) for p in roots], flush=True)
joints = [p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
cams = [p for p in stage.Traverse() if p.GetTypeName() == "Camera"]
print(f"revolute joints {len(joints)}, rigid bodies {len(bodies)}, cameras {len(cams)}")
print("joints:", [p.GetName() for p in joints])
print("cameras:", [str(p.GetPath()) for p in cams])
app.close()
