"""Kinematics cross-check, Isaac side: set fixed joint configurations, record every link pose in the pelvis frame.
Compare with scripts/dev/kin_check_mujoco.py.  Output: output/isaac/kin_isaac.json"""

import argparse
import json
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

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse, quat_mul, quat_inv  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.002, device="cuda:0", gravity=(0.0, 0.0, 0.0)))
cfg = ArticulationCfg(
  prim_path="/World/Robot",
  spawn=sim_utils.UsdFileCfg(usd_path=str(ROOT / "assets/g1_dex3_usd/g1_dex3.usd"),
                             rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True)),
  init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 2.0)),
  actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=1e4, damping=100.0)},
)
robot = Articulation(cfg)
sim.reset()
g = torch.Generator().manual_seed(0)
configs = [{n: 0.0 for n in robot.joint_names}]
for _ in range(4):
  configs.append({n: float((torch.rand(1, generator=g) - 0.5) * 1.0) for n in robot.joint_names})
out = []
for c in configs:
  q = torch.tensor([[c[n] for n in robot.joint_names]], device="cuda:0")
  lo, hi = robot.data.joint_pos_limits[0, :, 0], robot.data.joint_pos_limits[0, :, 1]
  q = torch.max(torch.min(q, hi), lo)
  for _ in range(3):
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    robot.set_joint_position_target(q)
    robot.write_data_to_sim()
    sim.step(render=False)
    robot.update(0.002)
  d = robot.data
  rp, rq = d.root_pos_w[0], d.root_quat_w[0]
  links = {}
  for i, b in enumerate(robot.body_names):
    p = quat_apply_inverse(rq[None], (d.body_pos_w[0, i] - rp)[None])[0]
    qq = quat_mul(quat_inv(rq[None]), d.body_quat_w[0, i][None])[0]
    links[b] = {"pos": p.tolist(), "quat": qq.tolist()}
  out.append({"q": dict(zip(robot.joint_names, q[0].tolist())), "q_actual": dict(zip(robot.joint_names, d.joint_pos[0].tolist())),
              "links": links})
(ROOT / "output/isaac").mkdir(parents=True, exist_ok=True)
(ROOT / "output/isaac/kin_isaac.json").write_text(json.dumps(out))
print("wrote kin_isaac.json", flush=True)
os._exit(0)
