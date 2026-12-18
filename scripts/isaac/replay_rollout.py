"""Open-loop divergence test: replay MuJoCo's exact PD-target sequence in Isaac/PhysX from the exact same start.

Input: output/replay/mujoco_rollout.npz/.json (scripts/dev/record_rollout.py). Nominal physics, no delay, no noise.
Reports when and where the two engines first differ: joints, pelvis, wrist, cube; relative to the moment the hand
first moves the cube in MuJoCo (contact). Output: output/replay/isaac_replay_report.json

  CUDA_VISIBLE_DEVICES=0 scripts/isaac/run.sh scripts/isaac/replay_rollout.py --export <run>/export
"""

import argparse
import json
import math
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
sys.excepthook = lambda t, v, tb: (__import__("traceback").print_exception(t, v, tb), sys.stdout.flush(), os._exit(1))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse, quat_mul, quat_inv  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((Path(args.export) / "deploy_spec.json").read_text())
J, SC = SPEC["joints"], SPEC["scene"]
names = list(J)
R = np.load(ROOT / "output/replay/mujoco_rollout.npz")
META = json.loads((ROOT / "output/replay/mujoco_rollout.json").read_text())
N, T = META["num_envs"], META["steps"]
DEV = "cuda:0"


@configclass
class SceneCfg(InteractiveSceneCfg):
  ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
  robot = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
      usd_path=str(ROOT / "assets/g1_dex3_usd/g1_dex3.usd"),
      rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
      articulation_props=sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=4)),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0, 0, 0.76)),
    actuators={"all": ImplicitActuatorCfg(
      joint_names_expr=[".*"], stiffness={n: J[n]["kp"] for n in names}, damping={n: J[n]["kd"] for n in names},
      effort_limit_sim={n: J[n]["effort_limit"] for n in names}, armature={n: J[n]["armature"] for n in names})},
  )
  table = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Table",
    spawn=sim_utils.CuboidCfg(size=tuple(2 * h for h in SC["table_half"]),
                              rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                              collision_props=sim_utils.CollisionPropertiesCfg(),
                              physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8)),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0, 0.25)))
  cube = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Cube",
    spawn=sim_utils.CuboidCfg(size=(2 * SC["cube_half"],) * 3, rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                              mass_props=sim_utils.MassPropertiesCfg(mass=SC["cube_mass"]),
                              collision_props=sim_utils.CollisionPropertiesCfg(),
                              physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0)),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.35, -0.1, 0.8)))
  plate = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Plate",
    spawn=sim_utils.CuboidCfg(size=tuple(2 * h for h in SC["plate_half"]), rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                              mass_props=sim_utils.MassPropertiesCfg(mass=SC["plate_mass"]),
                              collision_props=sim_utils.CollisionPropertiesCfg(),
                              physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8)),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.35, 0.1, 0.8)))


sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
  dt=META["physics_dt"], render_interval=META["decimation"], device=DEV,
  physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0)))
scene = InteractiveScene(SceneCfg(num_envs=N, env_spacing=2.5))
sim.reset()
robot, table, cube, plate = (scene[k] for k in ("robot", "table", "cube", "plate"))
org = scene.env_origins
mj_names = META["joint_names"]
perm = torch.tensor([mj_names.index(n) for n in robot.joint_names], device=DEV)  # isaac idx -> mujoco column
wrist = robot.body_names.index("right_wrist_yaw_link")
t_ = lambda k: torch.tensor(R[k], dtype=torch.float32, device=DEV)  # noqa: E731

robot.write_root_pose_to_sim(torch.cat([t_("init_root_pos") + org, t_("init_root_quat")], -1))
robot.write_root_velocity_to_sim(torch.zeros(N, 6, device=DEV))
q0 = t_("init_joint_pos")[:, perm]
robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
robot.set_joint_position_target(q0)
table.write_root_pose_to_sim(torch.cat([t_("init_table_pos") + org, t_("init_table_quat")], -1))
cube.write_root_pose_to_sim(torch.cat([t_("init_cube_pos") + org, t_("init_cube_quat")], -1))
plate.write_root_pose_to_sim(torch.cat([t_("init_plate_pos") + org, t_("init_plate_quat")], -1))
for o in (cube, plate):
  o.write_root_velocity_to_sim(torch.zeros(N, 6, device=DEV))
scene.write_data_to_sim()

tgt = t_("target")  # N, T, J (mujoco order)
I = {k: [] for k in ("joint_pos", "root_pos", "root_quat", "wrist_pos", "wrist_quat", "cube_pos")}
for t in range(T):
  robot.set_joint_position_target(tgt[:, t][:, perm])
  for _ in range(META["decimation"]):
    scene.write_data_to_sim()
    sim.step(render=False)
    scene.update(META["physics_dt"])
  d = robot.data
  I["joint_pos"].append(d.joint_pos[:, torch.argsort(perm)].clone())  # back to mujoco order
  I["root_pos"].append(d.root_pos_w - org)
  I["root_quat"].append(d.root_quat_w.clone())
  I["wrist_pos"].append(d.body_pos_w[:, wrist] - org)
  I["wrist_quat"].append(d.body_quat_w[:, wrist].clone())
  I["cube_pos"].append(cube.data.root_pos_w - org)
I = {k: torch.stack(v, 1) for k, v in I.items()}  # N, T, ...
M = {k: t_(k) for k in ("joint_pos", "root_pos", "root_quat", "wrist_pos", "wrist_quat", "cube_pos")}

# wrist position in the pelvis frame (removes whole-body drift), errors per step
def in_pelvis(P):
  return quat_apply_inverse(P["root_quat"].reshape(-1, 4), (P["wrist_pos"] - P["root_pos"]).reshape(-1, 3)).view(N, T, 3)


e_wrist_pel = torch.norm(in_pelvis(I) - in_pelvis(M), dim=-1)  # N, T
e_root = torch.norm(I["root_pos"] - M["root_pos"], dim=-1)
dq = quat_mul(quat_inv(M["root_quat"].reshape(-1, 4)), I["root_quat"].reshape(-1, 4))
e_root_rot = (2 * torch.acos(dq[:, 0].abs().clamp(max=1.0))).view(N, T) * 180 / math.pi
arm_cols = [mj_names.index(n) for n in SPEC["action"]["arm_joint_names"]]
hand_cols = [mj_names.index(n) for n in SPEC["action"]["grasp_joint_names"]]
e_arm = (I["joint_pos"][..., arm_cols] - M["joint_pos"][..., arm_cols]).abs().amax(-1)
e_hand = (I["joint_pos"][..., hand_cols] - M["joint_pos"][..., hand_cols]).abs().amax(-1)
e_cube = torch.norm(I["cube_pos"] - M["cube_pos"], dim=-1)
# first moment the cube moves (>3 mm) in MuJoCo = hand contact
moved = torch.norm(M["cube_pos"] - M["cube_pos"][:, :1], dim=-1) > 0.003
t_contact = torch.where(moved.any(1), moved.float().argmax(1), torch.full((N,), T, device=DEV))
dt = META["physics_dt"] * META["decimation"]


def first_above(e, thr):
  a = e > thr
  return torch.where(a.any(1), a.float().argmax(1), torch.full((N,), T, device=DEV))


def at(e, steps):
  return {f"t={s * dt:.1f}s": float(e[:, min(s, T - 1)].median()) for s in steps}


pre = torch.arange(T, device=DEV)[None] < t_contact[:, None]
rep = {
  "envs": N, "steps": T, "policy_dt": dt,
  "mujoco_first_cube_motion_s_median": float(t_contact.float().median() * dt),
  "before_contact_max": {
    "wrist_in_pelvis_cm": float((e_wrist_pel * pre).amax(1).median() * 100),
    "arm_joint_rad": float((e_arm * pre).amax(1).median()),
    "hand_joint_rad": float((e_hand * pre).amax(1).median()),
    "pelvis_pos_cm": float((e_root * pre).amax(1).median() * 100),
    "pelvis_rot_deg": float((e_root_rot * pre).amax(1).median()),
  },
  "first_time_s_median": {
    "wrist_in_pelvis_>1cm": float(first_above(e_wrist_pel, 0.01).float().median() * dt),
    "wrist_in_pelvis_>3cm": float(first_above(e_wrist_pel, 0.03).float().median() * dt),
    "cube_>1cm": float(first_above(e_cube, 0.01).float().median() * dt),
    "cube_>3cm": float(first_above(e_cube, 0.03).float().median() * dt),
    "pelvis_rot_>1deg": float(first_above(e_root_rot, 1.0).float().median() * dt),
  },
  "median_over_envs": {
    "wrist_in_pelvis_cm": {k: v * 100 for k, v in at(e_wrist_pel, [10, 25, 50, 75, 100, 150, 250]).items()},
    "arm_joint_rad": at(e_arm, [10, 25, 50, 75, 100, 150, 250]),
    "pelvis_rot_deg": at(e_root_rot, [10, 25, 50, 75, 100, 150, 250]),
    "cube_cm": {k: v * 100 for k, v in at(e_cube, [10, 25, 50, 75, 100, 150, 250]).items()},
  },
}
(ROOT / "output/replay/isaac_replay_report.json").write_text(json.dumps(rep, indent=1))
print("REPORT " + json.dumps(rep), flush=True)
os._exit(0)
