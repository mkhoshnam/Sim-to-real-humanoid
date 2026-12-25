"""Zero-shot sim-to-sim: run the MuJoCo-trained pick-and-place policy (exported ONNX) in Isaac Sim / PhysX.

Nothing is retrained or tuned for Isaac. Everything comes from the exported contract:
  <run>/export/policy.onnx       (executed here directly from its weights, no onnxruntime needed)
  <run>/export/deploy_spec.json  (joints, PD gains, actions, speed limits, camera, scene, timing)
  src/g1pp/perception.py         (the robot's own code: colour thresholds -> depth centroid -> pelvis frame)
  src/g1pp/imu.py                (the robot's own gravity estimator on raw gyro + accelerometer)

No simulator labels, poses or orientation reach the policy: it sees Isaac's RTX colour + depth images and Isaac's IMU
sensor (raw gyro + accelerometer), processed exactly as on the real robot. Simulator state is used only for scoring.

  CUDA_VISIBLE_DEVICES=0 scripts/isaac/run.sh scripts/isaac/run_policy.py --export logs/.../export \
      --num_envs 64 [--noise] [--video 6 --name isaac_v6_it1200]

Differences from training that are *intended* (that's the test): PhysX instead of MuJoCo (contacts, solver,
friction model), RTX rendering of the visual meshes instead of MuJoCo collision primitives, Isaac's camera.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--export", required=True, help="<run>/export directory")
ap.add_argument("--num_envs", type=int, default=64)
ap.add_argument("--noise", action="store_true", help="training-style sensor noise (perception + encoders + IMU)")
ap.add_argument("--video", type=int, default=0, help="record this many envs (episodes back to back)")
ap.add_argument("--name", default=None, help="video / metrics name")
ap.add_argument("--seconds", type=float, default=None, help="episode length (default: spec)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--init_from", default=None, help="npz from scripts/dev/record_rollout.py: start from MuJoCo's exact states")
ap.add_argument("--init_parts", default="all", choices=["all", "robot", "objects"],
                help="with --init_from: take only the robot state or only table/cube/plate from the recording")
ap.add_argument("--hand_init", default="soft_clamp", choices=["soft_clamp", "zero"],
                help="soft_clamp = training's reset semantics (joints clamped into 90%% of their range)")
ap.add_argument("--no_delay", action="store_true", help="no motor command delay (for paired comparisons)")
ap.add_argument("--start_arm_from_encoder", action="store_true",
                help="31B.3: initialize the previous arm target from measured joints for first-tick interpolation")
ap.add_argument("--frame_period", type=int, default=None, help="override camera frame period (paired tests)")
ap.add_argument("--latency", type=int, default=None, help="fixed perception latency in steps (paired tests)")
ap.add_argument("--dump", default=None, help="save per-step obs/actions to this npz")
ap.add_argument("--light", type=float, default=500.0,
                help="dome light intensity. 500: colours not washed out (as with D435 auto-exposure); 2500 washes the plate out")
ap.add_argument("--save_cam", default=None, help="save the first head-camera colour frames (16 envs) to this png")
ap.add_argument("--speed", type=float, default=None, help="rate-limiter speed scale (default: the spec's deploy value)")
# Step 34 (opt-in, defaults keep the previous behaviour exactly)
ap.add_argument("--grasp_rate", type=float, default=None,
                help="Step 34E: grip closing-rate scale on the spec's max rate (MuJoCo --grasp_rate); default = 1.0")
ap.add_argument("--grasp_close_rate", type=float, default=None,
                help="Step 35A: scale of the grip rate limit for closing only (with --grasp_open_rate); default = off")
ap.add_argument("--grasp_open_rate", type=float, default=None,
                help="Step 35A: scale of the grip rate limit for opening only (with --grasp_close_rate); default = off")
ap.add_argument("--solver_iters", default=None, help="Step 34C: PhysX solver position,velocity iterations (default 8,4)")
ap.add_argument("--body_damping", default=None,
                help="Step 34C: robot rigid-body linear,angular damping (default: the USD's values)")
ap.add_argument("--presettle", type=float, default=0.0,
                help="Step 34C: after the start state is written, let the standing robot settle for this many seconds "
                     "(legs at default, arm at its measured pose, hand open; physics only) before the controller starts")
ap.add_argument("--dump_props", default=None,
                help="Step 34C: write the robot's PhysX masses, COMs and inertias (as simulated) to this json")
ap.add_argument("--appearance_from", default=None,
                help="deploy_spec.json whose colour ranges to use (paired comparison with an older export)")
ap.add_argument("--object_lying", action="store_true", help="Step 32A (opt-in): the --object cylinder rests on its side "
                "(start pose from --init_from); resting / placing heights use the radius")
ap.add_argument("--nominal_colors", action="store_true", help="Step 31B.2 (opt-in): keep the spawn colours (cube red, "
                "plate blue, table brown, as MuJoCo without appearance DR) instead of per-env training-range colours")
ap.add_argument("--replay", default=None,
                help="Step 35B: npz with 'act' (T, N, 10): apply these raw actions open loop instead of the policy's")
ap.add_argument("--replay_switch", action="store_true",
                help="Step 35C (with --replay): replay only for steps t < until[env] (npz key 'until', (N,)); "
                     "the policy acts afterwards")
ap.add_argument("--hold", action="store_true", help="diagnostic: ignore the policy, hold the start pose (standing test)")
ap.add_argument("--push_level", type=int, default=0,
                help="v13 moving cube: k > 0 = every episode uses push stage k of g1pp/pusher_core.py (0 = static)")
ap.add_argument("--zero_cube_vel", action="store_true", help="ablation: feed 0 for the cube velocity input")
ap.add_argument("--start", default="mix", choices=["mix", "ready", "down"],
                help="start pose of the waist/arm (as in training): mix, ready pose, or arm hanging at the side")
ap.add_argument("--object", default=None, help="Step 31B.2 (opt-in): cyl:<diam>x<height> or box:<x>x<y>x<height> [m] "
                "replaces the cube (same colour, mass, friction); default = the spec's cube")
ap.add_argument("--trace", default=None, help="Step 31B.2 (opt-in): write a per-step diagnostic npz (object pose, grasp "
                "site distance, right-hand contact forces with the object, hand joints); simulator state, offline only")
ap.add_argument("--self_collision", action="store_true",
                help="PhysX self-collisions on (MuJoCo training has right arm vs body; default off as before)")
ap.add_argument("--free_space", action="store_true",
                help="Step 42 calibration: move table, object and plate out of reach (use with --replay)")
ap.add_argument("--match", default=None, help="Step 42: motor models npz (g1pp.motor_match)")
ap.add_argument("--match_mode", default=None, choices=["sense", "cmd", "both", "velpred"])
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
import onnx  # noqa: E402
import torch  # noqa: E402
from onnx import numpy_helper  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import Imu, ImuCfg, TiledCamera, TiledCameraCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz  # noqa: E402

from g1pp import imu as I  # noqa: E402  (pure torch; identical to training / real robot)
from g1pp import perception as P  # noqa: E402
from g1pp.pusher_core import PushWorld  # noqa: E402  (same world model as training)

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(args.export)
SPEC = json.loads((EXP / "deploy_spec.json").read_text())
torch.manual_seed(args.seed)
DEV = "cuda:0"
J = SPEC["joints"]
SC = SPEC["scene"]
OBJ_KIND, OBJ_DIMS = None, None
if args.object:  # Step 31B.2: fixed object geometry (world definition; the policy still only sees camera estimates)
  OBJ_KIND, _d = args.object.split(":")
  OBJ_DIMS = [float(x) for x in _d.split("x")]
  assert (OBJ_KIND == "cyl" and len(OBJ_DIMS) == 2) or (OBJ_KIND == "box" and len(OBJ_DIMS) == 3), args.object


def _cube_spawn_cls():
  if OBJ_KIND == "cyl":
    return sim_utils.CylinderCfg, dict(radius=OBJ_DIMS[0] / 2, height=OBJ_DIMS[1], axis="Z")
  if OBJ_KIND == "box":
    return sim_utils.CuboidCfg, dict(size=tuple(OBJ_DIMS))
  return sim_utils.CuboidCfg, dict(size=(2 * SC["cube_half"],) * 3)
CAM = SPEC["camera"]
ACT = SPEC["action"]
OBS = SPEC["observation"]
PER = SPEC["perception"]
TIM = SPEC["timing"]
if args.frame_period is not None:
  SPEC["perception"]["frame_period"] = args.frame_period
if args.latency is not None:
  SPEC["perception"]["latency_steps"] = [args.latency, args.latency]

# ---------------------------------------------------------------------------------------------------------------
# ONNX policy executed with torch (validates the deployable file itself)
# ---------------------------------------------------------------------------------------------------------------


class OnnxMLP:
  def __init__(self, path: Path):
    m = onnx.load(str(path))
    self.inits = {t.name: torch.tensor(numpy_helper.to_array(t).copy(), device=DEV) for t in m.graph.initializer}
    self.nodes = list(m.graph.node)
    self.inp = m.graph.input[0].name
    self.out = m.graph.output[0].name
    # stage 4: recurrent actor (inputs obs, h_in; outputs actions, h_out). The hidden state is carried here, one row
    # per env, zero at episode start (one episode per env in this script). The MLP path below is unchanged.
    self.h_name = m.graph.input[1].name if len(m.graph.input) > 1 else None
    self.h_out = m.graph.output[1].name if len(m.graph.output) > 1 else None
    self.h = None

  def __call__(self, x: torch.Tensor) -> torch.Tensor:
    v = dict(self.inits)
    v[self.inp] = x
    if self.h_name is not None:
      if self.h is None:
        self.h = torch.zeros(1, x.shape[0], self.inits_h(), device=DEV)
      v[self.h_name] = self.h
    for n in self.nodes:
      a = {at.name: onnx.helper.get_attribute_value(at) for at in n.attribute}
      i = [v[k] for k in n.input if k]
      if n.op_type == "Gemm":
        A, B = i[0], i[1]
        if a.get("transA", 0):
          A = A.T
        if a.get("transB", 0):
          B = B.T
        y = a.get("alpha", 1.0) * (A @ B)
        if len(i) > 2:
          y = y + a.get("beta", 1.0) * i[2]
      elif n.op_type == "Elu":
        y = torch.nn.functional.elu(i[0], alpha=a.get("alpha", 1.0))
      elif n.op_type == "Sub":
        y = i[0] - i[1]
      elif n.op_type == "Div":
        y = i[0] / i[1]
      elif n.op_type == "Add":
        y = i[0] + i[1]
      elif n.op_type == "Mul":
        y = i[0] * i[1]
      elif n.op_type == "Identity":
        y = i[0]
      elif n.op_type == "Constant":
        y = torch.tensor(numpy_helper.to_array(a["value"]).copy(), device=DEV)
      elif n.op_type == "Unsqueeze":
        y = i[0]
        for ax in sorted(int(k) for k in i[1].reshape(-1).tolist()):
          y = y.unsqueeze(ax)
      elif n.op_type == "Squeeze":
        y = i[0]
        for ax in sorted((int(k) for k in i[1].reshape(-1).tolist()), reverse=True):
          y = y.squeeze(ax)
      elif n.op_type == "GRU":
        y, h_out = self._gru([v[k] if k else None for k in n.input], n, a)  # keep positions (sequence_lens is empty)
        v[n.output[1]] = h_out
      else:
        raise NotImplementedError(n.op_type)
      v[n.output[0]] = y
    if self.h_name is not None:
      self.h = v[self.h_out]
    return v[self.out]

  def inits_h(self) -> int:
    g = next(n for n in self.nodes if n.op_type == "GRU")
    return int(next(onnx.helper.get_attribute_value(at) for at in g.attribute if at.name == "hidden_size"))

  @staticmethod
  def _gru(i, n, a):
    # ONNX GRU, one direction, gate order z, r, h; X [seq, batch, in], W [1, 3H, in], R [1, 3H, H], B [1, 6H]
    X, W, R = i[0], i[1][0], i[2][0]
    H = R.shape[1]
    B = i[3][0] if len(i) > 3 and i[3] is not None else torch.zeros(6 * H, device=X.device)
    h = i[5][0] if len(i) > 5 and i[5] is not None else torch.zeros(X.shape[1], H, device=X.device)
    assert a.get("linear_before_reset", 0) == 1 and a.get("direction", b"forward") in (b"forward", "forward")
    Wb, Rb = B[:3 * H], B[3 * H:]
    ys = []
    for t in range(X.shape[0]):
      gx = X[t] @ W.T + Wb
      gh = h @ R.T + Rb
      z = torch.sigmoid(gx[:, :H] + gh[:, :H])
      r = torch.sigmoid(gx[:, H:2 * H] + gh[:, H:2 * H])
      c = torch.tanh(gx[:, 2 * H:] + r * gh[:, 2 * H:])
      h = (1 - z) * c + z * h
      ys.append(h)
    return torch.stack(ys)[:, None], h[None]


# ---------------------------------------------------------------------------------------------------------------
# Scene (everything from the spec)
# ---------------------------------------------------------------------------------------------------------------

names = list(J.keys())
fy = 1.0  # focal length (arbitrary units); apertures set so the pinhole matches fovy / W / H exactly
t = math.tan(math.radians(CAM["fovy_deg"]) / 2)
v_ap = 2 * fy * t
h_ap = v_ap * CAM["width"] / CAM["height"]


@configclass
class SceneCfg(InteractiveSceneCfg):
  ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
  light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=args.light))
  robot = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
      usd_path=str(ROOT / "assets/g1_dex3_usd/g1_dex3.usd"),
      activate_contact_sensors=bool(args.trace),
      rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0,
                                                   **({} if args.body_damping is None else dict(
                                                     linear_damping=float(args.body_damping.split(",")[0]),
                                                     angular_damping=float(args.body_damping.split(",")[1])))),
      articulation_props=sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=args.self_collision,
        solver_position_iteration_count=8 if args.solver_iters is None else int(args.solver_iters.split(",")[0]),
        solver_velocity_iteration_count=4 if args.solver_iters is None else int(args.solver_iters.split(",")[1])),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
      pos=tuple(SPEC["root_init"]["pos"]), joint_pos={n: J[n]["default_pos"] for n in names}),
    actuators={"all": ImplicitActuatorCfg(
      joint_names_expr=[".*"],
      stiffness={n: J[n]["kp"] for n in names},
      damping={n: J[n]["kd"] for n in names},
      effort_limit_sim={n: J[n]["effort_limit"] for n in names},
      armature={n: J[n]["armature"] for n in names},
    )},
  )
  table = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Table",
    spawn=sim_utils.CuboidCfg(
      size=tuple(2 * h for h in SC["table_half"]),
      rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
      collision_props=sim_utils.CollisionPropertiesCfg(),
      physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8),
      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.45, 0.35)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.25)),
  )
  cube = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Cube",
    spawn=_cube_spawn_cls()[0](
      **_cube_spawn_cls()[1],
      rigid_props=sim_utils.RigidBodyPropertiesCfg(),
      mass_props=sim_utils.MassPropertiesCfg(mass=SC["cube_mass"]),
      collision_props=sim_utils.CollisionPropertiesCfg(),
      physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.1, 0.1)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.35, -0.1, 0.8)),
  )
  plate = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Plate",
    spawn=sim_utils.CuboidCfg(
      size=tuple(2 * h for h in SC["plate_half"]),
      rigid_props=sim_utils.RigidBodyPropertiesCfg(),
      mass_props=sim_utils.MassPropertiesCfg(mass=SC["plate_mass"]),
      collision_props=sim_utils.CollisionPropertiesCfg(),
      physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8),
      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.25, 0.85)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.35, 0.1, 0.8)),
  )
  # v13: visual-only pusher (hand / stick) behind the cube while it is pushed; kinematic, no collider
  pusher = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Pusher",
    spawn=sim_utils.CapsuleCfg(
      radius=0.022, height=0.18, axis="Z",
      rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
      collision_props=None,
      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.6, 0.5)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -3.0)),
  )
  head_cam = TiledCameraCfg(
    prim_path="{ENV_REGEX_NS}/Robot/pelvis/torso_link/d435",
    offset=TiledCameraCfg.OffsetCfg(pos=tuple(CAM["pos"]), rot=tuple(CAM["quat_wxyz_mujoco_convention"]),
                                    convention="opengl"),
    data_types=["rgb", "distance_to_image_plane"],  # raw sensor images only
    spawn=sim_utils.PinholeCameraCfg(focal_length=fy, horizontal_aperture=h_ap, vertical_aperture=v_ap,
                                     clipping_range=(0.05, 5.0)),
    width=CAM["width"], height=CAM["height"],
  )
  # pelvis IMU (frame of MuJoCo's imu_in_pelvis site); gravity_bias makes it read +9.81 up at rest, like a real one
  imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/pelvis/pelvis",  # body prim (links sit flat under Robot/pelvis)
              
               offset=ImuCfg.OffsetCfg(pos=tuple(OBS.get("imu_pos_pelvis", (0.04525, 0.0, -0.08339)))))


sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
  dt=TIM["physics_dt"], render_interval=TIM["decimation"], device=DEV,
  physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
))
scfg = SceneCfg(num_envs=args.num_envs, env_spacing=2.5)
def look_at_quat(eye, tgt):
  """(w,x,y,z) for a 'world'-convention camera (+x forward, +z up) at eye looking at tgt."""
  f = np.array(tgt, float) - np.array(eye, float)
  f /= np.linalg.norm(f)
  l = np.cross([0.0, 0.0, 1.0], f)
  l /= np.linalg.norm(l)
  u = np.cross(f, l)
  Rm = np.stack([f, l, u], axis=1)
  w = math.sqrt(max(0.0, 1 + Rm[0, 0] + Rm[1, 1] + Rm[2, 2])) / 2
  x = (Rm[2, 1] - Rm[1, 2]) / (4 * w)
  y = (Rm[0, 2] - Rm[2, 0]) / (4 * w)
  z = (Rm[1, 0] - Rm[0, 1]) / (4 * w)
  return (w, x, y, z)


EYE, TGT = (1.45, -1.05, 1.55), (0.3, -0.1, 0.8)
if args.video:
  scfg.video_cam = TiledCameraCfg(
    prim_path="{ENV_REGEX_NS}/VideoCam",
    offset=TiledCameraCfg.OffsetCfg(pos=EYE, rot=look_at_quat(EYE, TGT), convention="world"),
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 20.0)),
    width=480, height=360,
  )
if args.trace:  # Step 31B.2: right-hand links (palm = right_wrist_yaw_link, as in the MJCF) vs the object only
  from isaaclab.sensors import ContactSensorCfg  # noqa: E402
  HC_LINKS = ("right_hand_thumb_1_link", "right_hand_thumb_2_link", "right_hand_index_0_link", "right_hand_index_1_link",
              "right_hand_middle_0_link", "right_hand_middle_1_link", "right_wrist_yaw_link")  # MJCF sensor groups
  for _n in HC_LINKS:  # one sensor per link: PhysX filtered contacts need one filter entry per sensor body
    setattr(scfg, f"hc_{_n}", ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/pelvis/" + _n,
                                               filter_prim_paths_expr=["{ENV_REGEX_NS}/Cube"], history_length=0))
scene = InteractiveScene(scfg)


def _hsv(h, s_, v):
  import colorsys
  return colorsys.hsv_to_rgb((h % 360.0) / 360.0, s_, v)


def randomise_appearance():
  """Per-env cube / plate / table colours from the training ranges (deploy spec), set on the USD shaders."""
  import random

  from pxr import Gf, Usd, UsdShade

  rnd = random.Random(args.seed)
  stage = sim_utils.get_current_stage()
  ranges = (json.loads(Path(args.appearance_from).read_text()) if args.appearance_from else SPEC)["scene"]["appearance_dr"]
  pusher_ranges = [{"hue": (5.0, 35.0), "sat": (0.2, 0.6), "val": (0.35, 0.95)},  # hand / sleeve (skin)
                   {"hue": (0.0, 360.0), "sat": (0.0, 0.15), "val": (0.1, 0.9)}]  # stick (as training)
  for i in range(args.num_envs):
    for obj, key in (("Cube", "cube"), ("Plate", "plate"), ("Table", "table"), ("Pusher", "pusher")):
      r = ranges[key] if key != "pusher" else pusher_ranges[rnd.random() < 0.5]
      col = _hsv(rnd.uniform(*r["hue"]), rnd.uniform(*r["sat"]), rnd.uniform(*r["val"]))
      root = stage.GetPrimAtPath(f"/World/envs/env_{i}/{obj}")
      for prim in Usd.PrimRange(root):
        if prim.IsA(UsdShade.Shader):
          inp = UsdShade.Shader(prim).GetInput("diffuseColor")
          if inp:
            inp.Set(Gf.Vec3f(*col))


def hide_sites():
  """The MJCF importer turns MuJoCo sites (palm / grasp / foot / IMU markers, 1 cm red spheres) into visible
  geometry. They are not part of the robot (MuJoCo never renders them, the real G1 has none) and the colour
  threshold would take the red palm / grasp spheres for the cube. Make them invisible."""
  import re

  from pxr import Usd, UsdGeom

  xml = (ROOT / "assets/g1_dex3/g1_dex3.xml").read_text()
  site_names = set(re.findall(r'<site name="([^"]+)"', xml))
  stage = sim_utils.get_current_stage()
  n = 0
  for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/envs")):
    if prim.GetName() in site_names and prim.IsA(UsdGeom.Imageable):
      UsdGeom.Imageable(prim).MakeInvisible()
      n += 1
  print(f"hid {n} site prims ({len(site_names)} sites x {args.num_envs} envs)", flush=True)


hide_sites()
if not args.nominal_colors:
  randomise_appearance()
sim.reset()
robot: Articulation = scene["robot"]
if args.dump_props:  # Step 34C (opt-in): physical properties as PhysX simulates them, env 0
  from pxr import PhysxSchema  # noqa: E402

  _pv = robot.root_physx_view
  _damp = {}
  for _bn in robot.body_names:
    _pr = sim_utils.get_current_stage().GetPrimAtPath(f"/World/envs/env_0/Robot/{_bn}")
    if _pr.IsValid() and _pr.HasAPI(PhysxSchema.PhysxRigidBodyAPI):
      _api = PhysxSchema.PhysxRigidBodyAPI(_pr)
      _damp[_bn] = [_api.GetLinearDampingAttr().Get(), _api.GetAngularDampingAttr().Get()]
  Path(args.dump_props).write_text(json.dumps({
    "body_names": robot.body_names, "masses": _pv.get_masses()[0].tolist(), "coms": _pv.get_coms()[0].tolist(),
    "inertias": _pv.get_inertias()[0].tolist(), "rigid_body_damping": _damp,
    "solver_iters": args.solver_iters, "body_damping_arg": args.body_damping}, indent=1))
  print("dumped props to", args.dump_props, flush=True)
table: RigidObject = scene["table"]
cube: RigidObject = scene["cube"]
plate: RigidObject = scene["plate"]
pusher: RigidObject = scene["pusher"]
cam: TiledCamera = scene["head_cam"]
imu_s: Imu = scene["imu"]
N = args.num_envs
origins = scene.env_origins

jid = {n: i for i, n in enumerate(robot.joint_names)}
missing = set(names) - set(jid)
assert not missing, f"joints missing in Isaac: {missing}"
obs_ids = torch.tensor([jid[n] for n in OBS["obs_joint_names"]], device=DEV)
arm_ids = torch.tensor([jid[n] for n in ACT["arm_joint_names"]], device=DEV)
hand_ids = torch.tensor([jid[n] for n in ACT["grasp_joint_names"]], device=DEV)
held_ids = torch.tensor([jid[n] for n in ACT["held_joint_names"]], device=DEV)
waist_ids = torch.tensor([jid[n] for n in PER["waist_joint_names"]], device=DEV)
default = torch.tensor([J[n]["default_pos"] for n in robot.joint_names], device=DEV)[None].repeat(N, 1)
arm_scale = torch.tensor(ACT["arm_scale"], device=DEV)
arm_off = torch.tensor(ACT["arm_offset"], device=DEV)
dt = TIM["policy_dt"]
arm_step = torch.tensor(ACT["arm_max_vel_rad_s"], device=DEV) * dt * (args.speed if args.speed is not None
                                                                       else ACT.get("arm_speed_scale_deploy", 1.0))
INTERP = ACT.get("arm_target_interpolation", False)
g_open = torch.tensor(ACT["grasp_open"], device=DEV)
g_closed = torch.tensor(ACT["grasp_closed"], device=DEV)
g_step = ACT["grasp_max_rate_per_s"] * dt * (1.0 if args.grasp_rate is None else args.grasp_rate)
REPLAY = None
if args.replay:  # Step 35B, opt-in
  REPLAY = torch.as_tensor(np.load(args.replay)["act"], dtype=torch.float32, device=DEV)
  assert REPLAY.shape[1:] == (N, 10), f"replay shape {tuple(REPLAY.shape)} does not match {N} envs x 10"
UNTIL = None
if args.replay_switch:  # Step 35C, opt-in
  assert REPLAY is not None, "--replay_switch needs --replay"
  UNTIL = torch.as_tensor(np.load(args.replay)["until"], dtype=torch.long, device=DEV)
  assert UNTIL.shape == (N,)
ASYM = args.grasp_close_rate is not None or args.grasp_open_rate is not None  # Step 35A, opt-in
if ASYM:
  assert args.grasp_rate is None, "--grasp_rate and --grasp_close_rate/--grasp_open_rate exclude each other"
  g_close = g_step * (1.0 if args.grasp_close_rate is None else args.grasp_close_rate)  # g rises = closing
  g_opn = g_step * (1.0 if args.grasp_open_rate is None else args.grasp_open_rate)
wrist_body = robot.body_names.index("right_wrist_yaw_link")
grasp_off = torch.tensor([0.109, 0.061, 0.0], device=DEV)  # = MJCF right_grasp site (v12; was 0.135, 0.03, 0)
delay_lo, delay_hi = J["right_elbow_joint"]["cmd_delay_physics_steps"]

policy = OnnxMLP(EXP / "policy.onnx")
K = P.Intrinsics.from_fovy(CAM["width"], CAM["height"], CAM["fovy_deg"])
rays = P.pixel_rays(K, DEV)
noise = P.SimPerceptionNoise(P.SimPerceptionNoiseCfg() if args.noise else P.SimPerceptionNoiseCfg.off(), N, DEV)
noise.reset(torch.arange(N, device=DEV))
seg_cfg = P.ColorSegCfg(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in PER["color_seg"].items()})
imu_noise = I.SimImuNoise(N, DEV, None if args.noise else I.SimImuNoiseCfg(0.0, 0.0, 0.0, 0.0))
imu_noise.reset(torch.arange(N, device=DEV))
grav_est = I.GravityEstimator(N, DEV, dt, I.GravityEstimatorCfg(**{k: v for k, v in OBS["imu_estimator"].items()
                                                                   if k in ("k", "acc_sigma", "init_gate")}))
CUBE_VEL = bool(PER.get("cube_velocity", False))  # v13: + cube velocity from consecutive camera estimates
vel_cfg = PER.get("cube_velocity_filter", {})
tracker = P.RGBDTracker(N, DEV, dt, PER["max_age_s"], CUBE_VEL, vel_alpha=vel_cfg.get("alpha", 0.5),
                        vel_max=vel_cfg.get("max_m_s", 1.0), vel_max_gap=vel_cfg.get("max_gap_s", 0.25))
stream = P.SimRGBDStream(tracker, PER["frame_period"], PER["latency_steps"])
SHAPE = any(t["term"] == "shape" for t in OBS["order"])  # Step 43: camera shape inputs (off for 63-input policies)
shape_delay = P.SimShapeDelay(stream, P.ShapeTracker(N, DEV, dt)) if SHAPE else None
TN = OBS["train_noise"]
nz = (lambda x, s: x + (torch.rand_like(x) * 2 - 1) * s) if args.noise else (lambda x, s: x)


def U(lo, hi, n):
  return torch.rand(n, device=DEV) * (hi - lo) + lo


# ---------------------------------------------------------------------------------------------------------------
# Reset: same randomisation as training (robot base, table, cube, plate layout)
# ---------------------------------------------------------------------------------------------------------------
ids = torch.arange(N, device=DEV)
z0 = torch.zeros(N, device=DEV)
rp = torch.tensor(SPEC["root_init"]["pos"], device=DEV)[None].repeat(N, 1) + origins
rp[:, 0] += U(-0.02, 0.02, N)
rp[:, 1] += U(-0.03, 0.03, N)
rq = quat_from_euler_xyz(z0, z0, U(-0.12, 0.12, N))
robot.write_root_pose_to_sim(torch.cat([rp, rq], -1))
robot.write_root_velocity_to_sim(torch.zeros(N, 6, device=DEV))
q0 = default.clone()
# start pose as in training (events.reset_arm_start): arm hanging at the side (p_down) or near the ready pose
STP = SPEC["start_pose"]
down = q0[:, arm_ids].clone()
for k_, nm in enumerate(ACT["arm_joint_names"]):
  if nm in STP["down"]:
    down[:, k_] = STP["down"][nm]
if args.start == "mix":
  a_ = torch.where(torch.rand(N, 1, device=DEV) < STP["p_down"], torch.ones(N, 1, device=DEV),
                   STP["ready_max"] * torch.rand(N, 1, device=DEV))
else:
  a_ = torch.full((N, 1), 1.0 if args.start == "down" else 0.0, device=DEV)
q0[:, arm_ids] = q0[:, arm_ids] + a_ * (down - q0[:, arm_ids]) + U(-STP["noise"], STP["noise"], N * len(arm_ids)).view(N, -1)
if args.hand_init == "soft_clamp":  # mjlab reset_joints_by_offset clamps into the soft limits (factor 0.9)
  lim = robot.data.joint_pos_limits
  mid, half = lim.mean(-1), (lim[..., 1] - lim[..., 0]) / 2
  q0 = torch.max(torch.min(q0, mid + 0.9 * half), mid - 0.9 * half)
robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
robot.set_joint_position_target(q0)  # hold the start pose (as a real robot does); without this PhysX
# drives every joint toward 0 on the settle step -> jvel up to 8 rad/s at step 0 (Isaac 16-23% bug)
enc_bias = (U(-TN["encoder_bias"], TN["encoder_bias"], N * len(names)).view(N, -1) if args.noise
            else torch.zeros(N, len(names), device=DEV))

h = U(*SC["table_height"], N)
xf = U(*SC["table_front_x"], N)
tpos = torch.stack([xf + SC["table_half"][0], z0, h - SC["table_half"][2]], -1) + origins
table.write_root_pose_to_sim(torch.cat([tpos, quat_from_euler_xyz(z0, z0, U(*SC["table_yaw"], N))], -1))
L = SC["layout_pelvis_frame"]
k = 16
cx, cy = U(*L["cube_x"], N * k).view(N, k), U(*L["cube_y"], N * k).view(N, k)
px, py = U(*L["plate_x"], N * k).view(N, k), U(*L["plate_y"], N * k).view(N, k)
ok = torch.hypot(cx - px, cy - py) >= SC["min_separation"]
first = torch.where(ok.any(1), ok.float().argmax(1), torch.zeros(N, dtype=torch.long, device=DEV))
cx, cy, px, py = cx[ids, first], cy[ids, first], px[ids, first], py[ids, first]
ch = SC["cube_half"] if OBJ_DIMS is None else (OBJ_DIMS[0] / 2 if args.object_lying else OBJ_DIMS[-1] / 2)
cpos = torch.stack([cx, cy, h + ch + 0.002], -1) + origins
cube.write_root_pose_to_sim(torch.cat([cpos, quat_from_euler_xyz(z0, z0, U(-math.pi, math.pi, N))], -1))
cube.write_root_velocity_to_sim(torch.zeros(N, 6, device=DEV))
ppos = torch.stack([px, py, h + SC["plate_half"][2] + 0.002], -1) + origins
plate.write_root_pose_to_sim(torch.cat([ppos, quat_from_euler_xyz(z0, z0, U(*SC["plate_yaw"], N))], -1))
plate.write_root_velocity_to_sim(torch.zeros(N, 6, device=DEV))
if args.init_from:  # exact MuJoCo start states (positions env-local, quats wxyz, joints by name)
  R0 = np.load(args.init_from)
  mj_names = json.loads(Path(args.init_from).with_suffix(".json").read_text())["joint_names"]
  assert R0["init_root_pos"].shape[0] == N, "num_envs must match the recording"
  t0 = lambda k: torch.tensor(R0[k], dtype=torch.float32, device=DEV)  # noqa: E731
  perm = torch.tensor([mj_names.index(n) for n in robot.joint_names], device=DEV)
  if args.init_parts in ("all", "robot"):
    robot.write_root_pose_to_sim(torch.cat([t0("init_root_pos") + origins, t0("init_root_quat")], -1))
    robot.write_root_velocity_to_sim(torch.zeros(N, 6, device=DEV))
    qi = t0("init_joint_pos")[:, perm]
    robot.write_joint_state_to_sim(qi, torch.zeros_like(qi))
    robot.set_joint_position_target(qi)
if args.init_from and args.init_parts in ("all", "objects"):
  table.write_root_pose_to_sim(torch.cat([t0("init_table_pos") + origins, t0("init_table_quat")], -1))
  cube.write_root_pose_to_sim(torch.cat([t0("init_cube_pos") + origins, t0("init_cube_quat")], -1))
  plate.write_root_pose_to_sim(torch.cat([t0("init_plate_pos") + origins, t0("init_plate_quat")], -1))
  h = t0("init_table_pos")[:, 2] + SC["table_half"][2]
  for o in (cube, plate):
    o.write_root_velocity_to_sim(torch.zeros(N, 6, device=DEV))
if args.free_space:  # Step 42 (opt-in): nothing within reach, for the calibration motion
  _far = lambda x, y, z_: torch.cat([torch.tensor([x, y, z_], device=DEV) + origins,  # noqa: E731
                                     torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEV).expand(N, 4)], -1)
  table.write_root_pose_to_sim(_far(-1.5, 0.0, -5.0))
  cube.write_root_pose_to_sim(_far(-1.2, 0.9, 0.05))
  plate.write_root_pose_to_sim(_far(-1.2, -0.9, 0.05))
MM = None
if args.match:  # Step 42 (opt-in): reads only the policy observation and the policy's own actions
  assert args.match_mode and args.grasp_rate is None, "--match needs --match_mode and no --grasp_rate"
  from g1pp.motor_match import MotorMatch  # noqa: E402

  MM = MotorMatch(args.match, args.match_mode, str(EXP / "deploy_spec.json"),
                  args.speed if args.speed is not None else ACT.get("arm_speed_scale_deploy", 1.0), DEV,
                  close_rate=1.0 if args.grasp_close_rate is None else args.grasp_close_rate,
                  open_rate=1.0 if args.grasp_open_rate is None else args.grasp_open_rate)
  assert MM.spec.arm_names == ACT["arm_joint_names"] and MM.spec.hand_names == ACT["grasp_joint_names"]
# v13 moving cube (world only; the policy sees it through the camera)
LAY = SC["layout_pelvis_frame"]
push = PushWorld(N, DEV, dt, {"cube_x": LAY["cube_x"], "cube_y": LAY["cube_y"]}, p_static=0.0, fixed_stage=True)
push.reset(ids, args.push_level)
PARK = torch.tensor([0.0, 0.0, -3.0], device=DEV) + origins
QID = torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEV).expand(N, 4)
pusher.write_root_pose_to_sim(torch.cat([PARK, QID], -1))
pushed_max = torch.zeros(N, device=DEV)
cube_start_xy = cpos[:, :2].clone()
scene.write_data_to_sim()
sim.step(render=True)
scene.update(TIM["physics_dt"])

if args.presettle > 0:  # Step 34C (opt-in): start from a standing robot at rest
  _tg = default.clone()
  _tg[:, arm_ids] = robot.data.joint_pos[:, arm_ids]
  if args.init_from and "init_arm_target" in R0.files:  # the arm target MuJoCo held during its own settle
    _nm = [str(x) for x in R0["init_arm_target_names"]]
    _tg[:, arm_ids] = torch.tensor(R0["init_arm_target"], dtype=torch.float32, device=DEV)[
      :, [_nm.index(n) for n in ACT["arm_joint_names"]]]
  _tg[:, hand_ids] = g_open
  robot.set_joint_position_target(_tg)
  _ns = int(round(args.presettle / TIM["physics_dt"]))
  for _k in range(_ns):
    scene.write_data_to_sim()
    sim.step(render=(_k == _ns - 1))
    scene.update(TIM["physics_dt"])
# controller state (as on the robot)
arm_cmd = robot.data.joint_pos[:, arm_ids] + enc_bias[:, arm_ids]  # rate limiter starts at the encoder reading
gc = -torch.ones(N, 1, device=DEV)
last_act = torch.zeros(N, 10, device=DEV)
prev_target = default - enc_bias
if args.start_arm_from_encoder:
  prev_target[:, arm_ids] = arm_cmd - enc_bias[:, arm_ids]
lag = torch.randint(delay_lo, delay_hi + 1, (N,), device=DEV) if not args.no_delay else torch.zeros(N, dtype=torch.long, device=DEV)
dump = {"obs": [], "action": []}
stream.reset(ids)
if SHAPE:
  shape_delay.reset(ids)
noise.reset(ids)
raw = None

# metrics
T = int((args.seconds or TIM["episode_length_s"]) / dt)
rest_z = h + ch
carried = torch.zeros(N, dtype=torch.bool, device=DEV)
alive = torch.ones(N, dtype=torch.bool, device=DEV)
ever = {k_: torch.zeros(N, dtype=torch.bool, device=DEV) for k_ in ("grasp_lift", "success", "fell", "dropped", "success_loose_pre_v12")}
t_succ = torch.full((N,), float("nan"), device=DEV)
t_fell = torch.full((N,), float("nan"), device=DEV)  # (diagnostics) fall time, cause, tilt direction, phase
fall_info = []
max_tilt = torch.zeros(N, device=DEV)
final_succ = torch.zeros(N, dtype=torch.bool, device=DEV)
est_err = []
grav_err = []
est_vec = []  # signed (estimate - truth) in the pelvis frame
min_dg = torch.full((N,), 9.0, device=DEV)  # closest hand(grasp site)-cube distance
closed_near = torch.zeros(N, dtype=torch.bool, device=DEV)  # synergy >50% closed while within 4 cm of the cube
max_lift = torch.full((N,), -1.0, device=DEV)
cube_seen_ever = torch.zeros(N, dtype=torch.bool, device=DEV)
plate_ever = torch.zeros(N, dtype=torch.bool, device=DEV)  # failure breakdown (evaluation only)
centre_ever = torch.zeros(N, dtype=torch.bool, device=DEV)
cube_seen_frames = torch.zeros(N, device=DEV)
n_frames = 0
vel_stats = []
frames = {e: [] for e in range(min(args.video, N))}
if args.trace:
  HCS = [scene[f"hc_{_n}"] for _n in HC_LINKS]
  TRC = {k_: [] for k_ in ("obs", "obj_pos", "obj_quat", "d_g", "hand_force", "hand_q", "hand_tgt", "tips", "root_pos",
                           "alive")}
  sys.path.insert(0, str(ROOT / "scripts/vla/q24"))
  import q32_shape as QS  # noqa: E402  Step 32A: shape features from the robot's own RGB-D mask (offline study)
  TRC["shape"], TRC["shape_cap"] = [], []
  shp_now, shp_cap = None, False
  tip_ids = [robot.body_names.index(n_) for n_ in ("right_hand_thumb_2_link", "right_hand_index_1_link",
                                                    "right_hand_middle_1_link", "right_wrist_yaw_link")]

with torch.inference_mode():
  for step in range(T):
    # ---------------- observation (only robot-available signals) ----------------
    d = robot.data
    q_enc = d.joint_pos + enc_bias
    if SHAPE:  # same order as training: this step's gravity estimate exists before the camera features use it
      gyro, acc = imu_noise(imu_s.data.ang_vel_b, imu_s.data.lin_acc_b)
      gravity = grav_est.update(gyro, acc).clone()
    shape_packet = None
    if stream.capture_due:
      depth = cam.data.output["distance_to_image_plane"][..., 0].clone()
      depth[~torch.isfinite(depth)] = 0.0
      depth = noise.corrupt_depth(depth)
      rgb_cam = noise.corrupt_rgb(cam.data.output["rgb"][..., :3])
      m_cube, m_plate = P.color_masks(rgb_cam, seg_cfg)  # the robot's own segmentation
      frame_ok = noise.frame_ok()
      if step == 0:
        mask_px = {"cube": float(m_cube.sum((1, 2)).float().mean()), "plate": float(m_plate.sum((1, 2)).float().mean())}
      wq = q_enc[:, waist_ids] + (0.005 * torch.randn(N, 3, device=DEV) if args.noise else 0.0)
      if step == 0:
        cube_seen_at_start = m_cube.sum((1, 2)) >= PER["min_pixels"]
      cube_seen_ever |= m_cube.sum((1, 2)) >= PER["min_pixels"]
      cube_seen_frames += (m_cube.sum((1, 2)) >= PER["min_pixels"]).float()
      n_frames += 1
      if args.trace:  # offline study only: the same depth / mask / waist encoders the estimate below uses
        shp_now, shp_cap = QS.shape_feats(depth, m_cube, rays, wq, band=PER["cube_band"]), True
      raw = []
      for msk, band in ((m_cube, PER["cube_band"]), (m_plate, PER["plate_band"])):
        c_opt, _, valid = P.masked_centroid_optical(depth, msk, rays, PER["min_pixels"], band=band)
        raw.append((P.optical_to_pelvis(c_opt, wq), valid & frame_ok))
        if SHAPE and msk is m_cube:
          shape_packet = P.masked_shape(depth, m_cube, rays, c_opt, wq, gravity)
      if SHAPE:
        shape_now = shape_delay.update(shape_packet, frame_ok)  # before stream.update advances the tick
      objs = stream.update(raw, frame_ok)
    else:
      if SHAPE:
        shape_now = shape_delay.update()
      objs = stream.update()
    if args.zero_cube_vel and CUBE_VEL:
      objs[:, 10:13] = 0.0
    if CUBE_VEL and step % PER["frame_period"] == 0:  # diagnostic: camera velocity magnitude, cube resting vs moving
      _vt = torch.norm(cube.data.root_lin_vel_w[:, :2], dim=-1)
      _ve = torch.norm(objs[:, 10:12], dim=-1)
      vel_stats.append(torch.stack([_vt, _ve], -1)[alive & ~carried])
    if not SHAPE:
      gyro, acc = imu_noise(imu_s.data.ang_vel_b, imu_s.data.lin_acc_b)  # raw IMU sensor + IMU noise model
      gravity = grav_est.update(gyro, acc).clone()
    obs = torch.cat([
      nz(q_enc[:, obs_ids] - default[:, obs_ids], TN["joint_pos"]),
      nz(d.joint_vel[:, obs_ids], TN["joint_vel"]),
      gyro,
      gravity,
      last_act,
      objs,
      *([shape_now] if SHAPE else []),
    ], -1)
    assert obs.shape[1] == OBS["total_dim"]
    # (diagnostics only, not given to the policy) gravity estimate vs Isaac's true orientation
    grav_err.append(torch.rad2deg(torch.acos((grav_est.g * d.projected_gravity_b).sum(-1).clamp(-1, 1)))[alive])
    if step == 0:
      raw_rgb = cam.data.output["rgb"][..., :3].float()
      img_stats = {"raw_rgb_mean": float(raw_rgb.mean()), "raw_rgb_clipped_frac": float((raw_rgb >= 250).float().mean())}
      if args.save_cam:
        import imageio.v2 as iio
        r_ = raw_rgb[:16].byte().cpu().numpy()
        c_ = rgb_cam[:16].clamp(0, 255).byte().cpu().numpy()
        mm = np.zeros_like(c_)
        mm[m_cube[:16].cpu().numpy()] = (255, 0, 0)
        mm[m_plate[:16].cpu().numpy()] = (0, 80, 255)
        rows = [np.concatenate([r_[i], c_[i], mm[i]], 1) for i in range(min(16, N))]
        iio.imwrite(args.save_cam, np.concatenate([np.concatenate(rows[k:k + 4], 1) for k in range(0, len(rows), 4)], 0))
    # (diagnostic only, not given to the policy) perception error vs Isaac ground truth
    cube_b = quat_apply_inverse(d.root_quat_w, cube.data.root_pos_w - d.root_pos_w)
    vis = raw[0][1] & alive
    if vis.any():
      est_err.append(torch.norm(raw[0][0] - cube_b, dim=-1)[vis])
      est_vec.append((raw[0][0] - cube_b)[vis])

    # ---------------- policy + controller (identical to training / robot) ----------------
    a = policy(obs if MM is None else MM.observe(obs))
    if args.hold:
      a = torch.cat([(arm_cmd - arm_off) / arm_scale, -torch.ones(N, 1, device=DEV)], -1)
    if REPLAY is not None and UNTIL is not None:  # Step 35C (opt-in): replay before the switch step, policy after
      a = torch.where((step < UNTIL)[:, None], REPLAY[min(step, REPLAY.shape[0] - 1)], a)
    elif REPLAY is not None:  # Step 35B (opt-in): open-loop replay of recorded raw actions
      a = REPLAY[min(step, REPLAY.shape[0] - 1)].clone()
    if args.dump:
      dump["obs"].append(obs.cpu().numpy().copy())
      dump["action"].append(a.cpu().numpy().copy())
    last_act = a.clone()
    desired = arm_off + arm_scale * a[:, :9]
    arm_cmd = arm_cmd + (desired - arm_cmd).clamp(-arm_step, arm_step)
    g = a[:, 9:10].clamp(-1, 1)
    if ASYM:
      gc = gc + torch.minimum(torch.maximum(g - gc, torch.full_like(gc, -g_opn)), torch.full_like(gc, g_close))
    else:
      gc = gc + (g - gc).clamp(-g_step, g_step)
    hand_t = g_open + (gc + 1) * 0.5 * (g_closed - g_open)
    target = default.clone()
    target[:, arm_ids] = arm_cmd
    target[:, hand_ids] = hand_t
    if MM is not None:
      _d = MM.command(a)
      target[:, arm_ids] += _d[:, :MM.spec.n_arm]
      target[:, hand_ids] += _d[:, MM.spec.n_arm:]
    target = target - enc_bias  # commands are in encoder space
    for sub in range(TIM["decimation"]):
      if INTERP:  # robot-side controller: arm target linear from the previous cmd over the control period
        w = (sub + 1) / TIM["decimation"]
        target_s = target.clone()
        target_s[:, arm_ids] = prev_target[:, arm_ids] + w * (target[:, arm_ids] - prev_target[:, arm_ids])
      else:
        target_s = target
      use_new = (sub >= lag)[:, None]
      robot.set_joint_position_target(torch.where(use_new, target_s, prev_target))
      scene.write_data_to_sim()
      sim.step(render=(sub == TIM["decimation"] - 1))
      scene.update(TIM["physics_dt"])
    prev_target = target

    # ---------------- task metrics from Isaac state (evaluation only) ----------------
    d = robot.data
    wpos, wq_ = d.body_pos_w[:, wrist_body], d.body_quat_w[:, wrist_body]
    grasp_w = wpos + quat_apply(wq_, grasp_off.expand(N, 3))
    cw, pw = cube.data.root_pos_w, plate.data.root_pos_w
    d_g = torch.norm(grasp_w - cw, dim=-1)
    lift = cw[:, 2] - rest_z
    carried |= (d_g < 0.06) & (lift > 0.03)
    min_dg = torch.where(alive, torch.minimum(min_dg, d_g), min_dg)
    closed_near |= alive & (d_g < 0.04) & (gc[:, 0] > 0.0)
    max_lift = torch.where(alive, torch.maximum(max_lift, lift), max_lift)
    place_z = pw[:, 2] + SC["plate_half"][2] + ch
    d_xy = torch.norm(cw[:, :2] - pw[:, :2], dim=-1)
    on_plate = carried & (d_xy < SC["plate_half"][0] - 0.015) & ((cw[:, 2] - place_z).abs() < 0.012)
    still_away = (d_g > 0.08) & (torch.norm(cube.data.root_lin_vel_w, dim=-1) < 0.05)
    # v12 (= training): the cube centre within 4 cm of the plate centre, i.e. fully on the plate
    succ = on_plate & (d_xy < 0.04) & still_away
    ever["success_loose_pre_v12"] |= alive & on_plate & still_away  # old definition (up to 6.5 cm), for comparison
    tilt = torch.acos((-d.projected_gravity_b[:, 2]).clamp(-1, 1))
    fell = (d.root_pos_w[:, 2] - origins[:, 2] < 0.55) | (tilt > 0.5)
    dropped = cw[:, 2] < rest_z - 0.08
    ever["grasp_lift"] |= alive & carried
    newly = alive & succ & torch.isnan(t_succ)
    t_succ[newly] = (step + 1) * dt
    ever["success"] |= alive & succ
    plate_ever |= alive & on_plate
    centre_ever |= alive & on_plate & (d_xy < 0.04)
    newf = alive & fell
    if newf.any():
      t_fell[newf] = (step + 1) * dt
      gb = d.projected_gravity_b[newf]
      fall_info.append(torch.stack([torch.full_like(gb[:, 0], (step + 1) * dt), (d.root_pos_w[newf, 2] - origins[newf, 2] < 0.55).float(),
                                    gb[:, 0], gb[:, 1], carried[newf].float(), d_g[newf], gc[newf, 0]], -1))
    max_tilt = torch.where(alive, torch.maximum(max_tilt, tilt), max_tilt)
    ever["fell"] |= alive & fell
    ever["dropped"] |= alive & dropped
    if step == T - 1:
      final_succ = alive & succ
    if args.trace:  # simulator state, recorded after use; never read by the controller
      TRC["obs"].append(obs.cpu().numpy().copy())
      TRC["obj_pos"].append((cw - origins).cpu().numpy())
      TRC["obj_quat"].append(cube.data.root_quat_w.cpu().numpy())
      TRC["d_g"].append(d_g.cpu().numpy())
      TRC["hand_force"].append(torch.stack([torch.norm(c_.data.force_matrix_w[:, 0, 0], dim=-1) for c_ in HCS], 1)
                               .cpu().numpy())
      TRC["hand_q"].append(d.joint_pos[:, hand_ids].cpu().numpy())
      TRC["hand_tgt"].append((target[:, hand_ids] + enc_bias[:, hand_ids]).cpu().numpy())
      TRC["tips"].append((d.body_pos_w[:, tip_ids] - origins[:, None]).cpu().numpy())
      TRC["root_pos"].append((d.root_pos_w - origins).cpu().numpy())
      TRC["alive"].append(alive.cpu().numpy())
      TRC["shape"].append(shp_now.cpu().numpy() if shp_cap else np.full((N, QS.F), np.nan, np.float32))
      TRC["shape_cap"].append(shp_cap)
      shp_cap = False
    alive &= ~(fell | dropped)
    if args.push_level > 0:  # world: person / stick pushing the cube (Isaac has no contact sensor here: the hand
      # within 5 cm of the cube counts as touching it)
      touched = d_g < 0.05
      hands_off = ~touched & ~carried & (lift < 0.01)
      mass = torch.full((N,), SC["cube_mass"], device=DEV)
      f_, tq_, ppos_, pq_ = push.step(cw, cube.data.root_lin_vel_w, torch.full((N,), ch, device=DEV), mass, grasp_w,
                                      pw, origins, touched, hands_off)
      cube.set_external_force_and_torque(f_[:, None], tq_[:, None], is_global=True)
      act_ = push.visible[:, None]  # pushing or withdrawing
      pusher.write_root_pose_to_sim(torch.cat([torch.where(act_, ppos_, PARK), torch.where(act_, pq_, QID)], -1))
      pushed_max = torch.where(alive & ~carried, torch.maximum(pushed_max, torch.norm(cw[:, :2] - cube_start_xy, dim=-1)),
                               pushed_max)

    if args.video and step % 2 == 0:
      rgb = scene["video_cam"].data.output["rgb"][..., :3]
      for e in frames:
        ts_e = float(t_succ[e])
        if not (ts_e == ts_e and (step + 1) * dt > ts_e + 1.5) and bool(alive[e] | (step * dt < 1.0)):
          img = rgb[e].cpu().numpy().copy()
          # inset = what the robot's perception sees: camera-model colour image above depth + its own masks
          dd = (depth[e].clamp(0, 1.5) / 1.5).cpu().numpy()
          dimg = np.stack([dd] * 3, -1)
          dimg[m_cube[e].cpu().numpy()] = [1.0, 0.1, 0.1]
          dimg[m_plate[e].cpu().numpy()] = [0.2, 0.4, 1.0]
          col = rgb_cam[e].clamp(0, 255).cpu().numpy() / 255.0
          ins = np.concatenate([col, dimg], 0)
          ins = np.kron((ins * 255).astype(np.uint8), np.ones((1, 1, 1), dtype=np.uint8))
          img[-ins.shape[0] - 8:-8, -ins.shape[1] - 8:-8] = ins
          frames[e].append(img)

if args.dump:
  np.savez(args.dump, obs=np.stack(dump["obs"], 1), action=np.stack(dump["action"], 1))
if args.trace:
  np.savez_compressed(args.trace, **{k_: np.stack(v_) for k_, v_ in TRC.items()},
                      contact_bodies=np.array(HC_LINKS), table_h=h.cpu().numpy(), half_h=ch, shape_state_offset=-1,
                      success_ever=ever["success"].cpu().numpy(), kept=final_succ.cpu().numpy(),
                      carried_ever=ever["grasp_lift"].cpu().numpy(), fell=ever["fell"].cpu().numpy())
res = {k_: float(v.float().mean()) for k_, v in ever.items()}
res["success_at_end"] = float(final_succ.float().mean())
if args.start_arm_from_encoder:
  res["start_arm_from_encoder"] = True
ts = t_succ[~torch.isnan(t_succ)]
res["time_to_success_s_median"] = float(ts.median()) if len(ts) else None
e = torch.cat(est_err) if est_err else torch.zeros(1)
res["mask_pixels_at_start_mean"] = mask_px
res["image_at_start"] = img_stats
ge = torch.cat(grav_err)
res["gravity_estimate_err_deg"] = {"mean": float(ge.mean()), "p95": float(ge.quantile(0.95))}
res["light"] = args.light
res["cube_visibility"] = {"at_start": float(cube_seen_at_start.float().mean()), "ever": float(cube_seen_ever.float().mean()),
                         "frac_frames": float((cube_seen_frames / max(n_frames, 1)).mean()),
                         "success_if_seen_at_start": float(ever["success"][cube_seen_at_start].float().mean())
                         if cube_seen_at_start.any() else None,
                         "success_if_not_seen_at_start": float(ever["success"][~cube_seen_at_start].float().mean())
                         if (~cube_seen_at_start).any() else None}
res["stages"] = {"reached_<4cm": float((min_dg < 0.04).float().mean()), "reached_<2cm": float((min_dg < 0.02).float().mean()),
                 "closed_hand_near_cube": float(closed_near.float().mean()),
                 "cube_lifted_>2cm": float((max_lift > 0.02).float().mean()),
                 "min_hand_cube_dist_median": float(min_dg.median())}
res["cube_estimate_err_m"] = {"mean": float(e.mean()), "p95": float(e.quantile(0.95)),
                              "mean_vec_xyz_cm": (torch.cat(est_vec).mean(0) * 100).tolist() if est_vec else None,
                              "first_step_vec_xyz_cm": (est_vec[0].mean(0) * 100).tolist() if est_vec else None}
_cats = {"fell": ever["fell"], "object_off_table": ever["dropped"] & ~ever["fell"], "never_seen": ~cube_seen_ever,
         "not_reached": min_dg >= 0.04, "not_lifted": ~ever["grasp_lift"], "lost_in_carry": ~plate_ever,
         "placed_off_centre": ~centre_ever, "not_released": torch.ones_like(ever["success"])}
_left, res["failure_breakdown"] = ~ever["success"], {}  # first failing stage, fractions of all episodes
for _k, _m in _cats.items():
  _hit = _left & _m
  res["failure_breakdown"][_k] = float(_hit.float().mean())
  _left &= ~_hit
if fall_info:
  fi = torch.cat(fall_info)
  res["falls"] = {"n": len(fi), "rows_t_heightcause_gx_gy_carried_dhandcube_grasp": [[round(float(x), 3) for x in r] for r in fi]}
mt = torch.rad2deg(max_tilt[~ever["fell"]])
res["max_tilt_deg_not_fallen"] = {"p50": float(mt.median()), "p95": float(mt.quantile(0.95)), "max": float(mt.max())} if len(mt) else None
if vel_stats:
  vs = torch.cat(vel_stats)
  rest, mov = vs[vs[:, 0] < 0.01, 1], vs[vs[:, 0] >= 0.05, 1]
  res["cube_velocity_input"] = {"at_rest_p50_p90": [float(rest.median()), float(rest.quantile(0.9))] if len(rest) else None,
                                "moving_p50": float(mov.median()) if len(mov) else None, "zeroed": args.zero_cube_vel}
if args.push_level > 0:
  mv = push.n_moves > 0
  res["push"] = {"level": args.push_level, "episodes_pushed": float(mv.float().mean()),
                 "moves_per_episode": float(push.n_moves.mean()),
                 "cube_displacement_before_grasp_cm_p50": float(pushed_max[mv].median() * 100) if mv.any() else None,
                 "success_if_pushed": float(ever["success"][mv].float().mean()) if mv.any() else None}
res.update(hold=args.hold, num_envs=N, noise=args.noise, simulator="Isaac Sim (PhysX)", export=str(EXP),
           seed=args.seed, camera_timing="shared_rgbd")
if ASYM:
  res.update(grasp_close_rate=args.grasp_close_rate, grasp_open_rate=args.grasp_open_rate)
if args.free_space:
  res.update(free_space=True)
if MM is not None:
  res.update(match=args.match, match_mode=args.match_mode)
if REPLAY is not None:
  res.update(replay=args.replay)
if UNTIL is not None:
  res.update(replay_switch=True)
print("RESULT " + json.dumps(res))
name = args.name or f"isaac_{'noise' if args.noise else 'clean'}"
out = ROOT / "output/isaac"
out.mkdir(parents=True, exist_ok=True)
(out / f"{name}.json").write_text(json.dumps(res, indent=2))
if args.video:
  import imageio

  vd = ROOT / "output/video"
  vd.mkdir(parents=True, exist_ok=True)
  allf = []
  for e_, fr in frames.items():
    if fr:
      allf += fr + [np.zeros_like(fr[0])] * 8
  imageio.mimsave(str(vd / f"{name}.mp4"), allf, fps=25, macro_block_size=1)
  print("video", vd / f"{name}.mp4")
sys.stdout.flush()
os._exit(0)  # app.close() can hang with cameras; results are written
