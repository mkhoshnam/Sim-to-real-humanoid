"""Dump the robot's physical parameters as PhysX applies them (mass, joint limits, vel limits, friction, armature,
drive gains). Compare with MuJoCo: scripts/dev/props_mujoco.py.  Output: output/isaac/props_isaac.json"""

import argparse
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--export", required=True)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app
sys.excepthook = lambda t, v, tb: (__import__("traceback").print_exception(t, v, tb), os._exit(1))

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
J = json.loads((Path(args.export) / "deploy_spec.json").read_text())["joints"]
names = list(J)
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.002, device="cuda:0"))
robot = Articulation(ArticulationCfg(
  prim_path="/World/Robot",
  spawn=sim_utils.UsdFileCfg(usd_path=str(ROOT / "assets/g1_dex3_usd/g1_dex3.usd")),
  init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8)),
  actuators={"all": ImplicitActuatorCfg(
    joint_names_expr=[".*"], stiffness={n: J[n]["kp"] for n in names}, damping={n: J[n]["kd"] for n in names},
    effort_limit_sim={n: J[n]["effort_limit"] for n in names}, armature={n: J[n]["armature"] for n in names})},
))
sim.reset()
d = robot.data
v = robot.root_physx_view
out = {
  "total_mass": float(v.get_masses().sum()),
  "masses": dict(zip(robot.body_names, v.get_masses()[0].tolist())),
  "joints": {},
}
for i, n in enumerate(robot.joint_names):
  out["joints"][n] = {
    "limits": d.joint_pos_limits[0, i].tolist(),
    "vel_limit": float(d.joint_vel_limits[0, i]),
    "effort_limit": float(d.joint_effort_limits[0, i]),
    "stiffness": float(d.joint_stiffness[0, i]), "damping": float(d.joint_damping[0, i]),
    "armature": float(d.joint_armature[0, i]),
    "friction": float(d.joint_friction_coeff[0, i]) if hasattr(d, "joint_friction_coeff") else None,
  }
(ROOT / "output/isaac/props_isaac.json").write_text(json.dumps(out, indent=1))
print("wrote props", flush=True)
os._exit(0)
