"""Step 25: q24/scene_vis.py plus opt-in --layout fixed (both candidates in view, q24/layout.py) and --look
{abstain,look} (q24/look.py: act / abstain / turn the waist and re-select). Defaults reproduce Step 23 (edge, none).
Step 24 visibility diagnostic: exact copy of q22/scene.py plus an opt-in --dump of what the selector saw.
With --dump the vla camera also renders depth and the first-frame camera/object poses are saved for OFFLINE
analysis only; none of it is passed to the selector or the controller. Without --dump behaviour is unchanged.

Step 22, frozen controllers and camera-only shape selection. RGB-D teacher masks use named colours from text or the one-query relay.
Scene labels are for generation, scoring and offline recording metadata only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--selection", choices=["learned","static","largest","round","hue","v7"], required=True)
ap.add_argument("--matched_size",action="store_true")
ap.add_argument("--challenge", choices=["object","shape","plate","thin"])
ap.add_argument("--mirror", action="store_true")
ap.add_argument("--repeat", action="store_true")
ap.add_argument("--relay", action="store_true")
ap.add_argument("--lower", action="store_true")
ap.add_argument("--export", required=True, help="expert export dir (deploy_spec.json + policy.onnx); read only")
ap.add_argument("--num_envs", type=int, default=64)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--noise", action="store_true", help="training-style sensor noise for the expert")
ap.add_argument("--seconds", type=float, default=None)
ap.add_argument("--light", type=float, default=500.0)
ap.add_argument("--vla_res", type=int, nargs=2, default=(456, 256), help="VLA camera width height")
ap.add_argument("--video", type=int, default=0)
ap.add_argument("--save_cam", default=None, help="png grid of the first VLA-camera frames (16 envs) + instructions")
ap.add_argument("--name", default=None)
ap.add_argument("--record", default=None, help="write successful episodes here (25 Hz: VLA-camera mp4 + encoder q + commands + metadata)")
ap.add_argument("--vla", type=int, default=None, help="port of scripts/vla/gr00t_bridge_server.py: the VLA drives the robot instead of the expert")
ap.add_argument("--exec_h", type=int, default=8, help="VLA: actions executed per query (25 Hz steps)")
ap.add_argument("--record_tail_s", type=float, default=1.0,
                help="seconds recorded after success; <0 = until the episode ends (teaches the VLA to stay put after placing)")
ap.add_argument("--hue_tol", type=float, default=22.0, help="expert colour threshold half-width, degrees")
ap.add_argument("--pair", action="store_true",
                help="counterfactual test: envs 2j and 2j+1 share one scene (shapes, colours, poses, robot start); only "
                     "the instruction differs (another object or another plate, both inside the expert's ranges)")
ap.add_argument("--dagger_switch", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                help="DAgger (with --vla --record): the VLA drives until a per-env time in [LO, HI] s, then the expert takes "
                     "over; the expert runs passively the whole time (its own perception) and the recorded commands are "
                     "the expert's (labels), so kept episodes show recoveries from states the VLA reaches")
ap.add_argument("--hand_rate_limit", action="store_true",
                help="VLA: robot-side rate limit on the 7 finger targets (the expert's grasp-synergy max rate per joint)")
ap.add_argument("--vla_img_noise", action="store_true",
                help="VLA: D435-style corruption of the VLA's own RGB (per episode gain / white balance / offset / pixel "
                     "noise level, per frame noise, occasional blur and dropped frames, 0-2 frame camera delay)")
ap.add_argument("--vla_delay_s", type=float, default=0.0,
                help="VLA: inference delay; the robot keeps executing the previous chunk until the reply arrives, the "
                     "new chunk is used from the index matching its observation age (0 = sim waits, as before)")
ap.add_argument("--vla_delay_jitter_s", type=float, default=0.0,
                help="VLA: extra per-query delay, uniform in [0, J] s (own RNG); RTC still assumes --vla_delay_s")
ap.add_argument("--vla_delay_samples", type=Path,
                help="Optional measured batch-one timing file. Sample request delays at 25 Hz.")
ap.add_argument("--vla_blend", type=int, default=0,
                help="VLA: after a new chunk takes over, cross-fade from the old chunk over this many 25 Hz steps")
ap.add_argument("--vla_rtc", type=float, nargs=2, default=None, metavar=("EXTRA", "RAMP"),
                help="VLA: GR00T real-time chunking; the bridge inpaints the executing chunk into the new one: the first "
                     "delay steps frozen, then EXTRA steps with an exponential ramp of rate RAMP")
ap.add_argument("--commit", type=int, choices=[4,5,6], default=4)
ap.add_argument("--limited", action="store_true")
ap.add_argument("--layout", choices=["edge", "fixed"], default="edge")
ap.add_argument("--look", choices=["none", "abstain", "look", "always", "wait", "keep", "hold"], default="none",
                help="always/wait: Step 27 controls (--timing q27/q28); keep/hold: Step 28A controls (--timing q28)")
ap.add_argument("--save_look", default=None, help="png grid of the images used for the second selection")
ap.add_argument("--trace", action="store_true", help="Step 26 audit: per-step obs/actions/commands/encoders + sensor hashes "
                "(output/vla/<name>_trace.npz); recording only, nothing flows back")
ap.add_argument("--timing", choices=["legacy", "fixed", "q27", "q28"], default="legacy",
                help="fixed: Step 26b timing-corrected controller (look_t.py); legacy = Step 25 behaviour; "
                "q27: Step 27 (look_q27.py: settle from the noisy encoder signals, first-view timeout policy)")
ap.add_argument("--clear", choices=["down", "raise", "raise_restore"], default=None,
                help="--timing q28: arm clearance move before turning (look_q28.py)")
ap.add_argument("--ret", action="store_true", help="--timing q28: turn the waist back before handing over")
ap.add_argument("--stay", action="store_true", help="--timing q28: time control for --ret (hold turned, then hand over)")
ap.add_argument("--recover", action="store_true", help="--timing q28: bounded fresh-estimate recovery after a first-view timeout")
ap.add_argument("--stale_first", choices=["abstain", "release"], default="abstain",
                help="--timing q27: first-view timeout without a fresh estimate (Step 26b behaviour = release)")
ap.add_argument("--rule", choices=["legacy", "rank", "abs"], default="legacy",
                help="--timing q28: confidence rule of first and second views (look_q28.py; legacy = Steps 25-28A)")
ap.add_argument("--cand_meta", action="store_true", help="--timing q28: log candidate boxes / image-edge contact")
ap.add_argument("--diag_quat", action="store_true", help="Step 30 diagnostic: also record object orientations "
                "(quaternions) in the trace; simulator state, offline scoring only")
ap.add_argument("--grip_slow", type=float, default=1.0, help="Step 30 wrapper: scale on the gripper's closing rate "
                "(1 = unchanged; the frozen expert's own command is rate-limited more slowly when closing)")
ap.add_argument("--grip_gate", type=float, default=0.0, help="Step 30 wrapper: the gripper may not close further while "
                "the encoder-FK grasp point is farther than this (m) from the camera object estimate (0 = off)")
ap.add_argument("--aim_dz", type=float, default=0.0, help="Step 30 wrapper: lower the camera object height estimate "
                "given to the expert by this much (m) when valid (0 = off)")
ap.add_argument("--start_yaw", type=float, default=None, help="Step 28B feasibility: start waist yaw (rad, +-0.02 noise "
                "from its own generator) instead of the start-pose draw; the scene draws are unchanged (default: off)")
ap.add_argument("--done_hold", action="store_true", help="Step 31A: robot-side task-done trigger (scripts/vla/q24/"
                "done_trigger.py: camera says the carried object is on the plate, encoder FK says the hand is away, 0.5 s) "
                "-> hold the arm, waist and hand commands from then on (default: off)")
ap.add_argument("--cam_lat_extra", type=int, default=0, help="Step 31A2 stress: add this many policy steps to the expert's "
                "RGB-D delivery latency range (default 0)")
ap.add_argument("--cam_drop", type=float, default=0.0, help="Step 31A2 stress: drop each captured expert RGB-D frame with "
                "this probability (own generator; default 0)")
ap.add_argument("--occlude", type=float, default=0.0, help="Step 31A2 stress: one window of this many seconds per episode "
                "(start uniform 2-10 s, own generator) in which the object detection is invalid (plate still seen)")
ap.add_argument("--arm_kp_scale", type=float, default=1.0, help="Step 31A2 stress: scale the arm/waist joint stiffness "
                "(damping by its square root) in simulation; the policy and its spec are unchanged (default 1)")
ap.add_argument("--diag_bodies", action="store_true", help="Step 28A diagnostic: also record every robot body position "
                "(world minus env origin) in the trace; simulator state, offline scoring only")
ap.add_argument("--size_rng", action="store_true", help="Step 27: matched sizes drawn per layout from their own RNG "
                "(balanced within the run) instead of one size set per seed (seed %% 4)")
ap.add_argument("--render_det", action="store_true", help="Step 26 diagnostic: anti-aliasing Off + DL denoiser off "
                "(default: Isaac Lab render defaults)")
ap.add_argument("--dump", action="store_true", help="save selector inputs + analysis-only geometry (output/vla/<name>_dump.npz)")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import os  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402


def _die(t, v, tb):
  traceback.print_exception(t, v, tb)
  sys.stdout.flush()
  sys.stderr.flush()
  os._exit(1)


sys.excepthook = _die

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import Imu, ImuCfg, TiledCamera, TiledCameraCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz  # noqa: E402

from g1pp import imu as I  # noqa: E402
from g1pp import perception as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"scripts/vla/q22"))  # identity.py, vision.py and shape.pt exactly as in Step 23
sys.path.insert(0, str(Path(__file__).resolve().parent))  # q24: layout.py, look.py
import layout as LAYOUT  # noqa: E402
from look import Look, SELECT as LOOK_SELECT  # noqa: E402
from vision import parse as _parse  # noqa: E402
sys.path.insert(1, str(ROOT/"scripts/vla/q16"))
from identity import Identity
from commit import preview
import challenges
EXP = Path(args.export)
SPEC = json.loads((EXP / "deploy_spec.json").read_text())
torch.manual_seed(args.seed)
rnd = random.Random(args.seed)
DEV = "cuda:0"
PAIR = args.pair
J, SC, CAM, ACT, OBS, PER, TIM = (SPEC[k] for k in ("joints", "scene", "camera", "action", "observation", "perception",
                                                     "timing"))

# ---------------------------------------------------------------------------------------------------------------
# World vocabulary (generator side)
# ---------------------------------------------------------------------------------------------------------------
HUES = {"red": 0.0, "yellow": 58.0, "green": 120.0, "cyan": 182.0, "blue": 228.0, "purple": 282.0}  # >= 48 deg apart
NEUTRAL = {"white": (0.0, 0.03, 0.92), "grey": (0.0, 0.03, 0.5), "black": (0.0, 0.03, 0.12)}  # never masked (s < 0.3)
# objects (v17 training ranges: box half 2-3.5 cm aspect <= 1.6; cylinder r 2-3.3 cm, height 4-8 cm), upright
OBJ_V = [("block", (0.05, 0.05, 0.05)), ("block", (0.06, 0.045, 0.05)), ("block", (0.045, 0.045, 0.065)),
         ("block", (0.065, 0.05, 0.045)), ("cylinder", (0.025, 0.07)), ("cylinder", (0.03, 0.06)),
         ("cylinder", (0.022, 0.08)), ("cylinder", (0.033, 0.05))]
PLATE_V = [0.06, 0.07, 0.08, 0.09, 0.10]  # square plate half sizes (v17: 12-20 cm)
if PAIR:
  OBJ_V = [OBJ_V[0], OBJ_V[5]] if args.challenge=="shape" else [OBJ_V[0]]
  if args.matched_size:
    assert args.challenge=="shape"
    _SIZES = ((.054,.058),(.046,.070),(.064,.046),(.058,.052))
    if args.size_rng:  # Step 27: size set per layout from a separate RNG, balanced within the run; both objects of a
      # layout keep the same size (they differ only in shape). OBJ_V index = 2 * size + kind.
      OBJ_V = [v for w,h in _SIZES for v in (("block",(w,w,h)),("cylinder",(w/2,h)))]
      _np_ = args.num_envs // 2
      SIZE_OF_PAIR = (list(range(len(_SIZES))) * (_np_ // len(_SIZES) + 1))[:_np_]
      random.Random(args.seed + 5003).shuffle(SIZE_OF_PAIR)
    else:
      w,h = _SIZES[args.seed%4]
      OBJ_V = [("block",(w,w,h)),("cylinder",(w/2,h))]
  PLATE_V = [.06]
PLATE_HZ = SC["plate_half"][2]
N_OBJ, N_PLATE = 4, 2
OBJ_MASS = SC["cube_mass"]


def obj_variant(slot: int, env: int) -> int:
  if args.challenge == "thin" and slot == 0:
    return 6
  if args.size_rng:
    return 2 * SIZE_OF_PAIR[env // 2] + ((env // 2) + 3 * slot + args.seed) % 2
  return ((env // 2 if PAIR else env) + 3 * slot + args.seed) % len(OBJ_V)


def plate_variant(slot: int, env: int) -> int:
  return ((env // 2 if PAIR else env) + 2 * slot + args.seed) % len(PLATE_V)


def _obj_spawn(kind, dims):
  common = dict(rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=OBJ_MASS),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5)))
  if kind == "block":
    return sim_utils.CuboidCfg(size=dims, **common)
  return sim_utils.CylinderCfg(radius=dims[0], height=dims[1], axis="Z", **common)


def _plate_spawn(hx):
  return sim_utils.CuboidCfg(
    size=(2 * hx, 2 * hx, 2 * PLATE_HZ), rigid_props=sim_utils.RigidBodyPropertiesCfg(),
    mass_props=sim_utils.MassPropertiesCfg(mass=SC["plate_mass"]), collision_props=sim_utils.CollisionPropertiesCfg(),
    physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8),
    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5)))


def _multi(slot, cfgs, nvar_fn):
  # env i gets assets_cfg[i % len] (random_choice=False); rotate the list so env i gets variant nvar_fn(slot, i)
  # (--pair: each variant listed twice, so envs 2j and 2j+1 get the same one)
  if args.challenge == "thin" and slot == 0 and nvar_fn is obj_variant:
    return cfgs[6]
  if args.size_rng:  # explicit per-env list (env i gets assets_cfg[i]); check_variants() verifies the spawned sizes
    return sim_utils.MultiAssetSpawnerCfg(assets_cfg=[cfgs[nvar_fn(slot, i)] for i in range(args.num_envs)],
                                          random_choice=False)
  rot, rep_ = nvar_fn(slot, 0), (2 if PAIR else 1)
  return sim_utils.MultiAssetSpawnerCfg(assets_cfg=[cfgs[(rot + i // rep_) % len(cfgs)] for i in range(rep_ * len(cfgs))],
                                        random_choice=False)


# ---------------------------------------------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------------------------------------------
names = list(J.keys())
fy = 1.0
t_ = math.tan(math.radians(CAM["fovy_deg"]) / 2)
v_ap = 2 * fy * t_


def cam_cfg(path, w, h, types):
  return TiledCameraCfg(
    prim_path=path,
    offset=TiledCameraCfg.OffsetCfg(pos=tuple(CAM["pos"]), rot=tuple(CAM["quat_wxyz_mujoco_convention"]),
                                    convention="opengl"),
    data_types=types,
    spawn=sim_utils.PinholeCameraCfg(focal_length=fy, horizontal_aperture=v_ap * w / h, vertical_aperture=v_ap,
                                     clipping_range=(0.05, 5.0)),
    width=w, height=h)


@configclass
class SceneCfg(InteractiveSceneCfg):
  ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
  light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=args.light))
  robot = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
      usd_path=str(ROOT / "assets/g1_dex3_usd/g1_dex3.usd"),
      rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
      articulation_props=sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=4)),
    init_state=ArticulationCfg.InitialStateCfg(pos=tuple(SPEC["root_init"]["pos"]),
                                               joint_pos={n: J[n]["default_pos"] for n in names}),
    actuators={"all": ImplicitActuatorCfg(
      joint_names_expr=[".*"],
      stiffness={n: J[n]["kp"] * (args.arm_kp_scale if n in ACT["arm_joint_names"] else 1.0) for n in names},
      damping={n: J[n]["kd"] * (args.arm_kp_scale ** 0.5 if n in ACT["arm_joint_names"] else 1.0) for n in names},
      effort_limit_sim={n: J[n]["effort_limit"] for n in names}, armature={n: J[n]["armature"] for n in names})},
  )
  table = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Table",
    spawn=sim_utils.CuboidCfg(size=tuple(2 * h for h in SC["table_half"]),
                              rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                              collision_props=sim_utils.CollisionPropertiesCfg(),
                              physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8),
                              visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.45, 0.35))),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.25)))
  head_cam = cam_cfg("{ENV_REGEX_NS}/Robot/pelvis/torso_link/d435", CAM["width"], CAM["height"],
                     ["rgb", "distance_to_image_plane"])  # the expert's camera (as training)
  vla_cam = cam_cfg("{ENV_REGEX_NS}/Robot/pelvis/torso_link/d435_vla", args.vla_res[0], args.vla_res[1],
                    ["rgb", "distance_to_image_plane"] if args.dump else ["rgb"])
  if args.dump:  # keep data.pos_w / quat_w_ros current (default False = pose stays at spawn); rendering unchanged
    vla_cam = vla_cam.replace(update_latest_camera_pose=True)
  imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/pelvis/pelvis",
               offset=ImuCfg.OffsetCfg(pos=tuple(OBS.get("imu_pos_pelvis", (0.04525, 0.0, -0.08339)))))




def look_at_quat(eye, tgt):
  f = np.array(tgt, float) - np.array(eye, float)
  f /= np.linalg.norm(f)
  l_ = np.cross([0.0, 0.0, 1.0], f)
  l_ /= np.linalg.norm(l_)
  u = np.cross(f, l_)
  Rm = np.stack([f, l_, u], axis=1)
  w = math.sqrt(max(0.0, 1 + Rm[0, 0] + Rm[1, 1] + Rm[2, 2])) / 2
  return (w, (Rm[2, 1] - Rm[1, 2]) / (4 * w), (Rm[0, 2] - Rm[2, 0]) / (4 * w), (Rm[1, 0] - Rm[0, 1]) / (4 * w))


_rk = dict(render=sim_utils.RenderCfg(antialiasing_mode="Off", enable_dl_denoiser=False)) if args.render_det else {}
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
  dt=TIM["physics_dt"], render_interval=TIM["decimation"], device=DEV,
  physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0), **_rk))
scfg = SceneCfg(num_envs=args.num_envs, env_spacing=2.5, replicate_physics=False)
for k in range(N_OBJ):  # instance attributes (as video_cam in run_policy.py)
  setattr(scfg, f"obj{k}", RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Obj{k}",
                                          spawn=_multi(k, [_obj_spawn(*v) for v in OBJ_V], obj_variant),
                                          init_state=RigidObjectCfg.InitialStateCfg(pos=(-1.0, 0.3 * k, 0.1))))
for k in range(N_PLATE):
  setattr(scfg, f"plate{k}", RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Plate{k}",
                                            spawn=_multi(k, [_plate_spawn(v) for v in PLATE_V], plate_variant),
                                            init_state=RigidObjectCfg.InitialStateCfg(pos=(-1.5, 0.4 * k, 0.05))))
EYE, TGT = (1.45, -1.05, 1.55), (0.3, -0.1, 0.8)
if args.video:
  scfg.video_cam = TiledCameraCfg(prim_path="{ENV_REGEX_NS}/VideoCam",
                                  offset=TiledCameraCfg.OffsetCfg(pos=EYE, rot=look_at_quat(EYE, TGT), convention="world"),
                                  data_types=["rgb"],
                                  spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 20.0)),
                                  width=480, height=360)
scene = InteractiveScene(scfg)
N = args.num_envs


def _hsv(h, s_, v):
  import colorsys
  return colorsys.hsv_to_rgb((h % 360.0) / 360.0, s_, v)


def set_colour(path, col):
  from pxr import Gf, Usd, UsdShade
  stage = sim_utils.get_current_stage()
  n = 0
  for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
    if prim.IsA(UsdShade.Shader):
      inp = UsdShade.Shader(prim).GetInput("diffuseColor")
      if inp:
        inp.Set(Gf.Vec3f(*col))
        n += 1
  assert n > 0, f"no shader under {path}"


def hide_sites():
  import re

  from pxr import Usd, UsdGeom
  xml = (ROOT / "assets/g1_dex3/g1_dex3.xml").read_text()
  site_names = set(re.findall(r'<site name="([^"]+)"', xml))
  for prim in Usd.PrimRange(sim_utils.get_current_stage().GetPrimAtPath("/World/envs")):
    if prim.GetName() in site_names and prim.IsA(UsdGeom.Imageable):
      UsdGeom.Imageable(prim).MakeInvisible()


def check_variants():
  """The generator's per-env shape bookkeeping must match what Isaac spawned (bounding boxes)."""
  from pxr import Usd, UsdGeom
  stage = sim_utils.get_current_stage()
  cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
  for i in range(N):
    for k in range(N_OBJ):
      kind, dims = OBJ_V[obj_variant(k, i)]
      ext = cache.ComputeWorldBound(stage.GetPrimAtPath(f"/World/envs/env_{i}/Obj{k}")).ComputeAlignedRange().GetSize()
      want = dims if kind == "block" else (2 * dims[0], 2 * dims[0], dims[1])
      assert np.allclose(sorted(ext), sorted(want), atol=2e-3), (i, k, ext, want)
    for k in range(N_PLATE):
      ext = cache.ComputeWorldBound(stage.GetPrimAtPath(f"/World/envs/env_{i}/Plate{k}")).ComputeAlignedRange().GetSize()
      assert abs(ext[0] - 2 * PLATE_V[plate_variant(k, i)]) < 2e-3, (i, k, ext)


# ---------------------------------------------------------------------------------------------------------------
# Episode generation (labels: generator only)
# ---------------------------------------------------------------------------------------------------------------
TEMPLATES = ["put the {o} on the {p}", "pick up the {o} and place it on the {p}", "move the {o} to the {p}",
             "place the {o} onto the {p}", "put the {o} onto the {p}", "grab the {o} and put it on the {p}"]


def make_episode(i):
  n_obj = rnd.choice([2, 3, 3, 4, 4])
  n_pl = rnd.choice([1, 2])
  hue_names = rnd.sample(list(HUES), n_pl + n_obj)
  pl_cols, ob_cols = hue_names[:n_pl], hue_names[n_pl:]
  objs = []
  for k in range(n_obj):
    kind, dims = OBJ_V[obj_variant(k, i)]
    neutral = k > 0 and rnd.random() < 0.25  # slot 0 is always coloured (target candidate)
    cname = rnd.choice(list(NEUTRAL)) if neutral else ob_cols[k]
    h, s_, v = NEUTRAL[cname] if neutral else (HUES[cname] + rnd.uniform(-6, 6), rnd.uniform(0.7, 0.95),
                                                rnd.uniform(0.55, 0.95))
    half_h = dims[2] / 2 if kind == "block" else dims[1] / 2
    objs.append({"slot": k, "kind": kind, "dims": dims, "colour": cname, "hue": h, "rgb": _hsv(h, s_, v),
                 "half_h": half_h, "coloured": not neutral})
  plates = [{"slot": k, "half": PLATE_V[plate_variant(k, i)], "colour": c, "hue": HUES[c] + rnd.uniform(-6, 6),
             "rgb": _hsv(HUES[c], rnd.uniform(0.7, 0.95), rnd.uniform(0.55, 0.95))} for k, c in enumerate(pl_cols)]
  tgt = objs[0] if args.challenge=="thin" else rnd.choice([o for o in objs if o["coloured"]])
  tp = rnd.choice(plates)
  shape_word = "cylinder" if tgt["kind"] == "cylinder" else rnd.choice(["block", "cube"] if
                                                                         max(tgt["dims"]) / min(tgt["dims"]) < 1.15
                                                                         else ["block"])
  o_txt = f"{tgt['colour']} {shape_word}" if rnd.random() < 0.85 else f"{tgt['colour']} object"
  p_txt = f"{tp['colour']} plate"
  instr = rnd.choice(TEMPLATES).format(o=o_txt, p=p_txt)
  # layout (pelvis frame ~ env frame): target + target plate inside v17b's training ranges, the rest nearby.
  # Clearances scale with the plate size; if no layout fits, drop a distractor (never accept overlaps).
  L = SC["layout_pelvis_frame"]
  ok = False
  while not ok:
    for _ in range(400):
      pos = {("o", tgt["slot"]): (rnd.uniform(*L["cube_x"]), rnd.uniform(*L["cube_y"])),
             ("p", tp["slot"]): (rnd.uniform(*L["plate_x"]), rnd.uniform(*L["plate_y"]))}
      for o in objs:
        if o is not tgt:
          pos[("o", o["slot"])] = (rnd.uniform(0.27, 0.52), rnd.uniform(-0.48, 0.25))
      for p in plates:
        if p is not tp:
          pos[("p", p["slot"])] = (rnd.uniform(0.3, 0.5), rnd.uniform(-0.48, 0.25))
      size = {("o", o["slot"]): 0.045 for o in objs} | {("p", p["slot"]): p["half"] * 1.42 for p in plates}
      keys = list(pos)
      ok = all(math.dist(pos[a_], pos[b_]) >= size[a_] + size[b_] + 0.03
               for ia, a_ in enumerate(keys) for b_ in keys[ia + 1:])
      if ok:
        break
    if not ok:  # drop one distractor object (else the second plate) and retry
      extra = [o for o in objs if o is not tgt]
      if extra:
        objs.remove(extra[-1])
      else:
        plates.remove([p for p in plates if p is not tp][0])
  return {"env": i, "objects": objs, "plates": plates, "target": tgt["slot"], "target_plate": tp["slot"],
          "instruction": instr, "pos": {f"{k[0]}{k[1]}": v for k, v in pos.items()}, "layout_ok": ok,
          "n_dropped": n_obj - len(objs) + n_pl - len(plates)}


def make_pair(i):
  return LAYOUT.pair(i, args.challenge, args.mirror, args.repeat, rnd, obj_variant, OBJ_V, HUES, _hsv, layout=args.layout)


hide_sites()
check_variants()
if PAIR:
  assert N % 2 == 0, "--pair needs an even --num_envs"
  EP = [e for i in range(0, N, 2) for e in make_pair(i)]
else:
  EP = [make_episode(i) for i in range(N)]
table_rgb = [_hsv(rnd.uniform(30, 60), rnd.uniform(0.0, 0.2), rnd.uniform(0.3, 0.95)) for _ in range(N)]
if PAIR:
  table_rgb[1::2] = table_rgb[0::2]
for i, e in enumerate(EP):
  for o in e["objects"]:
    set_colour(f"/World/envs/env_{i}/Obj{o['slot']}", o["rgb"])
  for p in e["plates"]:
    set_colour(f"/World/envs/env_{i}/Plate{p['slot']}", p["rgb"])
  set_colour(f"/World/envs/env_{i}/Table", table_rgb[i])
sim.reset()

robot: Articulation = scene["robot"]
table: RigidObject = scene["table"]
objs_a = [scene[f"obj{k}"] for k in range(N_OBJ)]
plates_a = [scene[f"plate{k}"] for k in range(N_PLATE)]
cam: TiledCamera = scene["head_cam"]
vcam: TiledCamera = scene["vla_cam"]
imu_s: Imu = scene["imu"]
origins = scene.env_origins

jid = {n: i for i, n in enumerate(robot.joint_names)}
obs_ids = torch.tensor([jid[n] for n in OBS["obs_joint_names"]], device=DEV)
arm_ids = torch.tensor([jid[n] for n in ACT["arm_joint_names"]], device=DEV)
hand_ids = torch.tensor([jid[n] for n in ACT["grasp_joint_names"]], device=DEV)
waist_ids = torch.tensor([jid[n] for n in PER["waist_joint_names"]], device=DEV)
default = torch.tensor([J[n]["default_pos"] for n in robot.joint_names], device=DEV)[None].repeat(N, 1)
arm_scale = torch.tensor(ACT["arm_scale"], device=DEV)
arm_off = torch.tensor(ACT["arm_offset"], device=DEV)
dt = TIM["policy_dt"]
arm_step = torch.tensor(ACT["arm_max_vel_rad_s"], device=DEV) * dt * ACT.get("arm_speed_scale_deploy", 1.0)
INTERP = ACT.get("arm_target_interpolation", False)
g_open = torch.tensor(ACT["grasp_open"], device=DEV)
g_closed = torch.tensor(ACT["grasp_closed"], device=DEV)
g_step = ACT["grasp_max_rate_per_s"] * dt
wrist_body = robot.body_names.index("right_wrist_yaw_link")
grasp_off = torch.tensor([0.109, 0.061, 0.0], device=DEV)
GATE_FK = None
if args.grip_gate > 0:  # robot-side FK (MJCF chain, encoder readings) to the same grasp site as the metric
  from g1pp import safety as SF  # noqa: E402
  GATE_FK = SF.ChainFK(SF.Chain.load(str(Path(__file__).resolve().parents[3] / "output/vla/q30/right_grasp_chain.json")),
                       OBS["obs_joint_names"], DEV)
  assert torch.allclose(GATE_FK.site.cpu(), grasp_off.cpu())
DONE = None
if args.done_hold:  # Step 31A: the robot's own observation only (encoders, camera estimates); latched hold of own commands
  sys.path.insert(0, str(Path(__file__).resolve().parent))
  from done_trigger import DoneTrigger  # noqa: E402
  DONE = DoneTrigger(N, OBS["obs_joint_names"], default[0, obs_ids], DEV)
HOLD_ARM = HOLD_GC = None
delay_lo, delay_hi = J["right_elbow_joint"]["cmd_delay_physics_steps"]

from g1pp.runtime import OnnxPolicy  # noqa: E402  (torch ONNX executor, verified equal to run_policy.py's)

policy = OnnxPolicy(EXP / "policy.onnx", DEV)
K = P.Intrinsics.from_fovy(CAM["width"], CAM["height"], CAM["fovy_deg"])
rays = P.pixel_rays(K, DEV)
noise = P.SimPerceptionNoise(P.SimPerceptionNoiseCfg() if args.noise else P.SimPerceptionNoiseCfg.off(), N, DEV)
seg = P.ColorSegCfg(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in PER["color_seg"].items()})
imu_noise = I.SimImuNoise(N, DEV, None if args.noise else I.SimImuNoiseCfg(0.0, 0.0, 0.0, 0.0))
grav_est = I.GravityEstimator(N, DEV, dt, I.GravityEstimatorCfg(**{k: v for k, v in OBS["imu_estimator"].items()
                                                                   if k in ("k", "acc_sigma", "init_gate")}))
CUBE_VEL = bool(PER.get("cube_velocity", False))
vel_cfg = PER.get("cube_velocity_filter", {})
tracker = P.RGBDTracker(N, DEV, dt, PER["max_age_s"], CUBE_VEL, vel_alpha=vel_cfg.get("alpha", 0.5),
                        vel_max=vel_cfg.get("max_m_s", 1.0), vel_max_gap=vel_cfg.get("max_gap_s", 0.25))
_lat = [int(x) + args.cam_lat_extra for x in PER["latency_steps"]]  # Step 31A2 stress (0 = the spec's range)
stream = P.SimRGBDStream(tracker, PER["frame_period"], _lat)
STRESS = bool(args.cam_lat_extra or args.cam_drop or args.occlude or args.arm_kp_scale != 1.0 or args.done_hold
              or args.light != 500.0)
STRESS_G = torch.Generator(device=DEV)
STRESS_G.manual_seed(int(args.seed) + 7101)
OCC_T0 = 2.0 + 8.0 * torch.rand(N, generator=STRESS_G, device=DEV) if args.occlude else None
TERM_STEP = torch.full((N,), -1, dtype=torch.long, device=DEV)
TN = OBS["train_noise"]
nz = (lambda x, s: x + (torch.rand_like(x) * 2 - 1) * s) if args.noise else (lambda x, s: x)
h_obj, h_pl = torch.tensor([challenges.colours_from_text(e["instruction"], HUES) for e in EP], device=DEV).T
relay_data = None


def expert_masks(rgb):
  """The expert's colour segmentation (perception.color_masks with the thresholds centred on the instructed hues)."""
  h, s, v = P.rgb_to_hsv(rgb)
  sat = (s >= seg.s_min) & (v >= seg.v_min)
  dh = lambda c: torch.abs((h - c[:, None, None] + 180.0) % 360.0 - 180.0)  # noqa: E731
  return P._open(sat & (h_obj[:,None,None]>=0) & (dh(h_obj) <= args.hue_tol), seg.open_px), P._open(sat & (dh(h_pl) <= args.hue_tol), seg.open_px)


def U(lo, hi, n):
  if PAIR and n % N == 0:  # per-env draws: envs 2j and 2j+1 get the same values
    return torch.rand(N // 2, n // N, device=DEV).repeat_interleave(2, 0).reshape(-1) * (hi - lo) + lo
  return torch.rand(n, device=DEV) * (hi - lo) + lo


R1 = (lambda: U(0.0, 1.0, N).view(N, 1)) if PAIR else (lambda: torch.rand(N, 1, device=DEV))


# ---------------------------------------------------------------------------------------------------------------
# Reset (robot as training; table as training; objects from the episodes)
# ---------------------------------------------------------------------------------------------------------------
ids = torch.arange(N, device=DEV)
z0 = torch.zeros(N, device=DEV)
rp = torch.tensor(SPEC["root_init"]["pos"], device=DEV)[None].repeat(N, 1) + origins
rp[:, 0] += U(-0.02, 0.02, N)
rp[:, 1] += U(-0.03, 0.03, N)
robot.write_root_pose_to_sim(torch.cat([rp, quat_from_euler_xyz(z0, z0, U(-0.12, 0.12, N))], -1))
robot.write_root_velocity_to_sim(torch.zeros(N, 6, device=DEV))
q0 = default.clone()
STP = SPEC["start_pose"]
down = q0[:, arm_ids].clone()
for k_, nm in enumerate(ACT["arm_joint_names"]):
  if nm in STP["down"]:
    down[:, k_] = STP["down"][nm]
a_ = torch.where(R1() < STP["p_down"], torch.ones(N, 1, device=DEV), STP["ready_max"] * R1())
q0[:, arm_ids] = q0[:, arm_ids] + a_ * (down - q0[:, arm_ids]) + U(-STP["noise"], STP["noise"], N * len(arm_ids)).view(N, -1)
if args.start_yaw is not None:  # own generator: every other draw of the scene stays identical
  _sy_g = torch.Generator(device=DEV).manual_seed(args.seed + 6007)
  q0[:, arm_ids[0]] = args.start_yaw + (torch.rand(N, generator=_sy_g, device=DEV) * 2 - 1) * 0.02
lim = robot.data.joint_pos_limits
mid, half = lim.mean(-1), (lim[..., 1] - lim[..., 0]) / 2
q0 = torch.max(torch.min(q0, mid + 0.9 * half), mid - 0.9 * half)
robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
robot.set_joint_position_target(q0)
# sensor corruption has its own RNG so clean and --noise runs share every physical initial condition (review 12-14)
_sens_g = torch.Generator(device=DEV).manual_seed(args.seed + 7919)
enc_bias = ((torch.rand(N, len(names), generator=_sens_g, device=DEV) * 2 - 1) * TN["encoder_bias"] if args.noise
            else torch.zeros(N, len(names), device=DEV))
th = U(*SC["table_height"], N)
xf = U(*SC["table_front_x"], N)
table.write_root_pose_to_sim(torch.cat([torch.stack([xf + SC["table_half"][0], z0, th - SC["table_half"][2]], -1) + origins,
                                        quat_from_euler_xyz(z0, z0, U(*SC["table_yaw"], N))], -1))
QID = torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEV)
active_o = torch.zeros(N, N_OBJ, dtype=torch.bool, device=DEV)
half_h = torch.full((N, N_OBJ), 0.025, device=DEV)
for k in range(N_OBJ):
  pos = origins.clone()
  pos[:, 0] += -1.0
  pos[:, 1] += 0.3 * k
  pos[:, 2] += 0.1
  yaw = U(-math.pi, math.pi, N)
  for i, e in enumerate(EP):
    o = [o for o in e["objects"] if o["slot"] == k]
    if o:
      x, y = e["pos"][f"o{k}"]
      pos[i] = origins[i] + torch.tensor([x, y, float(th[i]) + o[0]["half_h"] + 0.002], device=DEV)
      active_o[i, k] = True
      half_h[i, k] = o[0]["half_h"]
  objs_a[k].write_root_pose_to_sim(torch.cat([pos, quat_from_euler_xyz(z0, z0, yaw)], -1))
  objs_a[k].write_root_velocity_to_sim(torch.zeros(N, 6, device=DEV))
for k in range(N_PLATE):
  pos = origins.clone()
  pos[:, 0] += -1.5
  pos[:, 1] += 0.4 * k
  pos[:, 2] += 0.05
  for i, e in enumerate(EP):
    if any(p["slot"] == k for p in e["plates"]):
      x, y = e["pos"][f"p{k}"]
      pos[i] = origins[i] + torch.tensor([x, y, float(th[i]) + PLATE_HZ + 0.002], device=DEV)
  plates_a[k].write_root_pose_to_sim(torch.cat([pos, quat_from_euler_xyz(z0, z0, U(*SC["plate_yaw"], N))], -1))
  plates_a[k].write_root_velocity_to_sim(torch.zeros(N, 6, device=DEV))
scene.write_data_to_sim()
sim.step(render=True)
scene.update(TIM["physics_dt"])

tgt = torch.tensor([e["target"] for e in EP], device=DEV)
ph = torch.tensor([[p["half"] for p in e["plates"] if p["slot"] == e["target_plate"]][0] for e in EP], device=DEV)
tpl = torch.tensor([e["target_plate"] for e in EP], device=DEV)


def obj_pos():
  return torch.stack([o.data.root_pos_w for o in objs_a], 1)  # [N, K, 3]


def plate_pos():
  return torch.stack([p.data.root_pos_w for p in plates_a], 1)


start_xy = obj_pos()[..., :2].clone()
arm_cmd = robot.data.joint_pos[:, arm_ids] + enc_bias[:, arm_ids]
gc = -torch.ones(N, 1, device=DEV)
last_act = torch.zeros(N, 10, device=DEV)
prev_target = default - enc_bias
lag = torch.randint(delay_lo, delay_hi + 1, (N,), device=DEV)
if PAIR:
  lag[1::2] = lag[0::2]
for x_ in (stream, noise, imu_noise):
  x_.reset(ids)

T = int((args.seconds or TIM["episode_length_s"]) / dt)
carried = torch.zeros(N, dtype=torch.bool, device=DEV)
alive = torch.ones(N, dtype=torch.bool, device=DEV)
ever = {k_: torch.zeros(N, dtype=torch.bool, device=DEV) for k_ in ("grasp_lift", "success", "fell", "dropped")}
final_succ = torch.zeros(N, dtype=torch.bool, device=DEV)
t_succ = torch.full((N,), float("nan"), device=DEV)
min_dg = torch.full((N,), 9.0, device=DEV)
grabbed_other = torch.zeros(N, dtype=torch.bool, device=DEV)
first_lifted = torch.full((N,), -1, dtype=torch.long, device=DEV)
on_plate_ever = torch.zeros(N, N_PLATE, dtype=torch.bool, device=DEV)
plate_half = torch.zeros(N, N_PLATE, device=DEV)
for i, e in enumerate(EP):
  for p in e["plates"]:
    plate_half[i, p["slot"]] = p["half"]
seen_frames = torch.zeros(N, device=DEV)
n_frames = 0
est_err = []
frames = {e: [] for e in range(min(args.video, N))}
REC = args.record is not None
VLA = args.vla is not None
if VLA:
  import pickle
  import socket
  import struct
  from collections import deque
  sock = socket.create_connection(("127.0.0.1", args.vla))

  def vla_query(req):
    b = pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(b)) + b)
    n = struct.unpack("!Q", _recv_n(8))[0]
    return pickle.loads(_recv_n(n))

  def _recv_n(n):
    buf = bytearray()
    while len(buf) < n:
      ch = sock.recv(min(1 << 22, n - len(buf)))
      assert ch, "bridge closed"
      buf += ch
    return bytes(buf)

  HAND_ORDER = ["index_0", "index_1", "middle_0", "middle_1", "thumb_0", "thumb_1", "thumb_2"]  # REAL_G1 right_hand
  ARM7 = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
  hand_from = torch.tensor([HAND_ORDER.index(n.replace("right_hand_", "").replace("_joint", ""))
                            for n in ACT["grasp_joint_names"]], device=DEV)
  vla_hist = deque(maxlen=21)  # 25 Hz VLA frames
  hand_cmd = None
  if args.hand_rate_limit:
    hand_step = g_step * (g_closed - g_open).abs() / 2  # expert: target = open + (gc+1)/2 (closed-open), |dgc| <= g_step
  if args.vla_img_noise:  # per-episode camera parameters (the VLA's view only; the expert keeps its own model)
    _g = torch.Generator(device=DEV).manual_seed(args.seed + 991)
    _u = lambda lo, hi, *sh: torch.rand(*sh, generator=_g, device=DEV) * (hi - lo) + lo  # noqa: E731
    cam_gain = _u(0.75, 1.25, N, 1, 1, 1) * _u(0.92, 1.08, N, 1, 1, 3)  # exposure x white balance
    cam_off = _u(-10.0, 10.0, N, 1, 1, 1)
    cam_sig = _u(1.0, 6.0, N, 1, 1, 1)  # pixel noise std (0-255)
    cam_lag = torch.randint(0, 3, (N,), generator=_g, device=DEV)  # camera delay in 25 Hz frames (0-80 ms)
    raw_hist = deque(maxlen=3)
    prev_seen = None

  def vla_frame():
    """The VLA's camera frame (uint8 numpy [N, H, W, 3]); with --vla_img_noise a corrupted, possibly delayed one."""
    global prev_seen
    img = vcam.data.output["rgb"][..., :3].float()
    if not args.vla_img_noise:
      return img.to(torch.uint8).cpu().numpy()
    img = img * cam_gain + cam_off + torch.randn(img.shape, generator=_g, device=DEV) * cam_sig
    blur = torch.rand(N, generator=_g, device=DEV) < 0.1  # motion/focus blur on some frames
    if blur.any():
      x = img[blur].permute(0, 3, 1, 2)
      img[blur] = torch.nn.functional.avg_pool2d(x, 3, 1, 1, count_include_pad=False).permute(0, 2, 3, 1)
    raw_hist.append(img.clamp(0, 255).to(torch.uint8))
    while len(raw_hist) < raw_hist.maxlen:  # first frame: pre-fill the history (static scene) so every lag applies
      raw_hist.appendleft(raw_hist[0])
    lag = cam_lag
    seen = torch.stack(list(raw_hist), 0)[len(raw_hist) - 1 - lag, torch.arange(N, device=DEV)]
    if prev_seen is not None:  # dropped frame: the previous image again
      drop = torch.rand(N, generator=_g, device=DEV) < 0.03
      seen[drop] = prev_seen[drop]
    prev_seen = seen
    return seen.cpu().numpy()
  chunk, chunk_t0 = None, -10**9
  instr = [e["instruction"] for e in EP]
  vla_times = []
  pending, pending_t0 = None, 0
  delay_f = int(round(args.vla_delay_s * 25))  # 25 Hz chunk steps
  jit_f = int(round(args.vla_delay_jitter_s * 25))
  if args.vla_delay_samples:
    if delay_f or jit_f:
      raise ValueError("Measured timing replaces the fixed latency and jitter flags")
    timing = json.loads(args.vla_delay_samples.read_text())
    delay_ticks = sorted(math.ceil(v / 40) for v in timing["ms"])
    delay_f = args.commit
    assert args.exec_h == 8 and args.hand_rate_limit and args.vla_rtc == [0, 3]
    assert max(delay_ticks) < args.exec_h and delay_f < args.exec_h
    raw_delays, corrections, checks = [], [], []
    forecast = None
    if delay_f < 1 or max(delay_ticks) + max(args.exec_h, max(delay_ticks)) + 1 >= 40:
      raise ValueError("Measured delay outside the supported 40-step plan")
    command_changes = []
  import random as _random
  _jit = _random.Random(args.seed + 31)
  cur_delay, old, old_t0, blend_t0, delays = delay_f, None, 0, -10**9, []
DAG = args.dagger_switch is not None
if DAG:
  assert VLA and REC, "--dagger_switch needs --vla and --record"
  dag_t = U(args.dagger_switch[0], args.dagger_switch[1], N)
  dag_step = (dag_t / dt).long()
  dag_step = dag_step - dag_step % 2  # takeover on a recording (25 Hz) step
rec_ids = torch.tensor([jid[n] for n in names], device=DEV)  # deploy-spec joint order
rec = {"img": [], "q": [], "cmd": []}
import time  # noqa: E402

assert (args.selection=="v7")==VLA and not DAG and not REC and not args.relay
identity=None
if args.selection not in ("v7","hue"):
  with torch.random.fork_rng(devices=[0]):
    identity=Identity([e["instruction"] for e in EP], ROOT/"output/vla/q22/shape.pt",args.selection,DEV,K.width,K.height)
  high_rng=torch.Generator(device=DEV).manual_seed(410000+args.seed)
  seed_state=high_rng.get_state()
  initializing=True
if args.timing == "fixed":
  from look_t import LookT  # noqa: E402
  assert identity is not None and CUBE_VEL, "--timing fixed needs the selector and the tracker's capture timestamps"
  LK = LookT(args.look, [_parse(e["instruction"])[1] for e in EP], N, DEV, stream.latency.clone())
elif args.timing == "q27":
  from look_q27 import LookQ27  # noqa: E402
  assert identity is not None and CUBE_VEL, "--timing q27 needs the selector and the tracker's capture timestamps"
  assert int(obs_ids[0]) == jid["waist_yaw_joint"]  # the settle check reads the policy's own noisy yaw signals
  LK = LookQ27(args.look, [_parse(e["instruction"])[1] for e in EP], N, DEV, stream.latency.clone(), dt,
               args.stale_first)
elif args.timing == "q28":
  from look_q28 import LookQ28, POSE as LK_POSE, RETURN as LK_RETURN  # noqa: E402
  from look_t import TURN as LK_TURN, SELECT as LK_SELECT  # noqa: E402
  assert identity is not None and CUBE_VEL and int(obs_ids[0]) == jid["waist_yaw_joint"]
  _clear = default[0, arm_ids].clone()  # the expert's own 'down' start pose (fixed calibration, robot-side)
  for k_, nm in enumerate(ACT["arm_joint_names"]):
    if nm in STP["down"]:
      _clear[k_] = STP["down"][nm]
  LK = LookQ28(args.look, [_parse(e["instruction"])[1] for e in EP], N, DEV, stream.latency.clone(), dt,
               args.stale_first, clear=args.clear, ret=args.ret, recover=args.recover, clear_pose=_clear, seed=args.seed,
               stay=args.stay, rule=args.rule, cand_meta=args.cand_meta)
  TRK_P = torch.zeros(N, 3, device=DEV)  # last RGB-D estimate of the locked track (pelvis frame, sensor side)
  TRK_OK = torch.zeros(N, dtype=torch.bool, device=DEV)
  PRE_DISP = torch.zeros(N, N_OBJ, device=DEV)  # evaluation only: peak displacement before the expert drives
  OBS_DISP = torch.zeros(N, N_OBJ, device=DEV)  # evaluation only: peak displacement during pose/turn/return
  _cR, _cp = (x_.to(DEV) for x_ in P.torso_T_optical_nominal())
else:
  assert args.look in ("none", "abstain", "look"), "--look always/wait need --timing q27"
  LK = Look(args.look, [_parse(e["instruction"])[1] for e in EP], N, DEV) if identity is not None else None
# timing audit (both implementations; robot-side quantities only: who drives, lock time, tracker capture stamps)
AUD = dict(lock_step=torch.full((N,), -1, dtype=torch.long, device=DEV), drive_pre=torch.zeros(N, device=DEV),
           drive_stale=torch.zeros(N, device=DEV), releases=torch.zeros(N, device=DEV),
           releases_stale=torch.zeros(N, device=DEV), first_drive=torch.full((N,), -1, dtype=torch.long, device=DEV),
           prev_drive=torch.zeros(N, dtype=torch.bool, device=DEV))
assert LK is not None or (args.look == "none" and args.layout == "edge")
look_imgs = {}
yaw_j = jid["waist_yaw_joint"]
initial_guess=[None]*N
DUMP={}
def _dump_frame(high, attempted, step):
  # Analysis only: called after identity.initialize() has already decided; nothing here flows back.
  ids_=torch.where(attempted)[0].tolist()
  if not ids_: return
  clean=vcam.data.output["rgb"][..., :3].to(torch.uint8).cpu().numpy()
  depth=torch.nan_to_num(vcam.data.output["distance_to_image_plane"][..., 0],nan=0.,posinf=0.).cpu().numpy()
  hi=high.to(torch.uint8).cpu().numpy()
  cpos=vcam.data.pos_w.cpu().numpy(); cq=vcam.data.quat_w_ros.cpu().numpy(); Kc=vcam.data.intrinsic_matrices.cpu().numpy()
  op=torch.stack([a.data.root_pos_w for a in objs_a],1).cpu().numpy(); oq=torch.stack([a.data.root_quat_w for a in objs_a],1).cpu().numpy()
  rp=robot.data.root_pos_w.cpu().numpy(); rq=robot.data.root_quat_w.cpu().numpy()
  for i in ids_:
    DUMP[i]=dict(high=hi[i],clean=clean[i],depth=depth[i].astype(np.float16),frame=identity.frame,step=step,
                 locked=bool(identity.locked[i]),cam_pos=cpos[i],cam_quat_ros=cq[i],K=Kc[i],obj_pos=op[i],obj_quat=oq[i],
                 robot_pos=rp[i],robot_quat=rq[i])
TR = None
if args.trace:  # Step 26: recording only (every value is copied after it was used)
  import hashlib
  def _h(x):  # per-env 64-bit digest of the exact bytes
    a_ = x.contiguous().cpu().numpy()
    return np.array([int.from_bytes(hashlib.sha1(a_[i].tobytes()).digest()[:8], "little") for i in range(a_.shape[0])],
                    dtype=np.uint64)
  TR = {k: [] for k in ("obs", "act", "cmd", "q", "gc", "phase", "locked", "rng", "obj_w", "root_w", "carried", "d_g",
                        "alive")}
  TRC = {k: [] for k in ("step", "h_rgb", "h_depth", "h_rgb_n", "h_depth_n", "obj_est", "obj_ok", "pl_est", "pl_ok",
                         "frame_ok", "px_obj", "px_pl")}
  TRH = {"step": [], "frame": [], "offered": [], "h_high": []}
  TR0 = {}
t0 = time.time()
with torch.inference_mode():
  for step in range(T):
    d = robot.data
    q_enc = d.joint_pos + enc_bias
    _locked_before = identity.locked.clone() if identity is not None else None
    if args.timing in ("fixed", "q27", "q28"):
      assert stream.tick == step
      LK.deliver(identity, step)  # selector decisions on frames whose delivery time is now
    if args.relay and step == 0:
      assert VLA and not args.noise and args.challenge == "object"
      frame = vla_frame()
      proposal = vla_query(dict(q=q_enc[:,rec_ids].cpu().numpy(), joint_names=names,
                                instruction=instr, video=np.stack([frame,frame],1)))
      pose = torch.as_tensor(proposal["right_wrist_eef_9d"], device=DEV)
      rgb0 = cam.data.output["rgb"][..., :3]
      dep0 = torch.nan_to_num(cam.data.output["distance_to_image_plane"][...,0], nan=0., posinf=0.)
      centres, good = [], []
      palette = pose.new_tensor(list(HUES.values()))
      for hue in palette:
        h_obj = hue.expand(N)
        mask, _ = expert_masks(rgb0)
        centre, _, ok = P.masked_centroid_optical(dep0,mask,rays,PER["min_pixels"],band=PER["cube_band"])
        centres.append(P.optical_to_pelvis(centre,q_enc[:,waist_ids]))
        good.append(ok)
      h_obj = challenges.choose({"right_wrist_eef_9d":pose},torch.stack(centres,1),torch.stack(good,1),palette,h_pl)
      relay_data = dict(queries=1,selected=h_obj.tolist(),palette=HUES)
      VLA = False
      sock.close()
    if stream.capture_due:
      depth = cam.data.output["distance_to_image_plane"][..., 0].clone()
      depth[~torch.isfinite(depth)] = 0.0
      if TR is not None:
        _c_rgb, _c_dep = cam.data.output["rgb"][..., :3].clone(), depth.clone()
      depth = noise.corrupt_depth(depth)
      rgb_cam = noise.corrupt_rgb(cam.data.output["rgb"][..., :3])
      m_obj, m_pl = expert_masks(rgb_cam)
      frame_ok = noise.frame_ok()
      if args.cam_drop > 0:  # Step 31A2 stress: whole captured frames lost
        frame_ok = frame_ok & (torch.rand(N, generator=STRESS_G, device=DEV) >= args.cam_drop)
      if identity is not None and args.timing in ("fixed", "q27", "q28"):
        cand = LK.capture_need(identity, step)
        if cand.any():
          with torch.random.fork_rng(devices=[0]):
            torch.cuda.set_rng_state(seed_state,0)
            high=noise.corrupt_rgb(vcam.data.output["rgb"][..., :3])
            seed_state=torch.cuda.get_rng_state(0)
          LK.store(step, identity.frame, high.byte(), frame_ok, cand)
          if TR is not None:
            TRH["step"].append(step); TRH["frame"].append(int(identity.frame)); TRH["offered"].append(cand.cpu().numpy())
            TRH["h_high"].append(_h(high))
        if args.timing == "q28" and LK.reproj.any():  # waist moving: move the window by encoder reprojection
          wq_ = q_enc[:, waist_ids]
          r_, p_ = P.pelvis_T_torso(wq_[:, 0], wq_[:, 1], wq_[:, 2])
          po_ = ((r_.transpose(1, 2) @ (TRK_P - p_).unsqueeze(-1)).squeeze(-1) - _cp) @ _cR
          zc_ = po_[:, 2].clamp_min(0.05)
          uv_ = torch.stack([K.fx * po_[:, 0] / zc_ + K.cx, K.fy * po_[:, 1] / zc_ + K.cy], -1)
          use_ = LK.reproj & TRK_OK & (po_[:, 2] > 0.05)
          identity.center = torch.where(use_[:, None], uv_, identity.center)
        m_obj=identity.restrict(m_obj,frame_ok)
        if args.timing == "q28" and LK.reproj.any():  # association log (sensor side)
          cnt_ = m_obj.sum((1, 2))
          for i_ in torch.where(LK.reproj)[0].tolist():
            lg_ = LK.log[i_]
            lg_["reproj_frames"] = lg_.get("reproj_frames", 0) + 1
            lg_["reproj_miss"] = lg_.get("reproj_miss", 0) + int(cnt_[i_] < 4 or not bool(frame_ok[i_]))
      elif identity is not None:
        need = LK.need_select(identity)  # 'none': identical calls to Step 23 (frames 0-7 while any env is unlocked)
        if need.any():
          with torch.random.fork_rng(devices=[0]):
            torch.cuda.set_rng_state(seed_state,0)
            high=noise.corrupt_rgb(vcam.data.output["rgb"][..., :3])
            seed_state=torch.cuda.get_rng_state(0)
          _att=(frame_ok & ~identity.locked).clone() if args.dump else None
          offered = frame_ok & need
          second = offered & (LK.phase == LOOK_SELECT)
          identity.initialize(high,offered)
          if TR is not None:
            TRH["step"].append(step); TRH["frame"].append(int(identity.frame)); TRH["offered"].append(offered.cpu().numpy())
            TRH["h_high"].append(_h(high))
          if args.dump: _dump_frame(high,_att,step)
          if args.save_look:
            for i_ in torch.where(second)[0].tolist():
              if i_ not in look_imgs and len(look_imgs) < 16: look_imgs[i_] = high[i_].byte().cpu().numpy()
          LK.after_select(identity, offered, step, arm_cmd)
        m_obj=identity.restrict(m_obj,frame_ok)
      if step == 0:
        mask_px = {"target": float(m_obj.sum((1, 2)).float().mean()), "plate": float(m_pl.sum((1, 2)).float().mean())}
        if args.save_cam:
          from PIL import Image, ImageDraw
          vr = vcam.data.output["rgb"][..., :3].byte().cpu().numpy()
          tiles = []
          for i in range(min(16, N)):
            im = Image.fromarray(vr[i])
            ImageDraw.Draw(im).text((4, 4), EP[i]["instruction"], fill=(255, 255, 255))
            tiles.append(np.asarray(im))
          rows = [np.concatenate(tiles[r:r + 4], 1) for r in range(0, len(tiles), 4)]
          Path(args.save_cam).parent.mkdir(parents=True, exist_ok=True)
          Image.fromarray(np.concatenate(rows, 0)).save(args.save_cam)
      wq = q_enc[:, waist_ids] + (0.005 * torch.randn(N, 3, device=DEV) if args.noise else 0.0)
      seen_frames += (m_obj.sum((1, 2)) >= PER["min_pixels"]).float()
      n_frames += 1
      raw = []
      for msk, band in ((m_obj, PER["cube_band"]), (m_pl, PER["plate_band"])):
        c_opt, _, valid = P.masked_centroid_optical(depth, msk, rays, PER["min_pixels"], band=band)
        raw.append((P.optical_to_pelvis(c_opt, wq), valid & frame_ok))
      if OCC_T0 is not None:  # Step 31A2 stress: the object is not detected inside its occlusion window
        _t = step * dt
        raw[0] = (raw[0][0], raw[0][1] & ~((_t >= OCC_T0) & (_t < OCC_T0 + args.occlude)))
      objs = stream.update(raw, frame_ok)
      if args.timing == "q28":  # the locked track's latest pelvis-frame estimate (sensor side)
        TRK_P = torch.where(raw[0][1][:, None], raw[0][0], TRK_P)
        TRK_OK = TRK_OK | raw[0][1]
      if TR is not None:
        TRC["step"].append(step); TRC["h_rgb"].append(_h(_c_rgb)); TRC["h_depth"].append(_h(_c_dep))
        TRC["h_rgb_n"].append(_h(rgb_cam)); TRC["h_depth_n"].append(_h(depth))
        TRC["obj_est"].append(raw[0][0].cpu().numpy()); TRC["obj_ok"].append(raw[0][1].cpu().numpy())
        TRC["pl_est"].append(raw[1][0].cpu().numpy()); TRC["pl_ok"].append(raw[1][1].cpu().numpy())
        TRC["frame_ok"].append(frame_ok.cpu().numpy())
        TRC["px_obj"].append(m_obj.sum((1, 2)).cpu().numpy()); TRC["px_pl"].append(m_pl.sum((1, 2)).cpu().numpy())
        if step == 0:
          TR0.update(rgb0=_c_rgb.to(torch.uint8).cpu().numpy(), depth0=_c_dep.cpu().numpy(),
                     rgb0_n=rgb_cam.to(torch.uint8).cpu().numpy())
      # Evaluation only, after the sensor packet is formed. Never read by the selector.
      if step<=14:
        actual=quat_apply_inverse(d.root_quat_w[:,None,:].expand(-1,N_OBJ,-1).reshape(-1,4),
               (obj_pos()-d.root_pos_w[:,None,:]).reshape(-1,3)).view(N,N_OBJ,3)
        nearest=(actual-raw[0][0][:,None]).norm(dim=-1).masked_fill(~active_o,float("inf")).argmin(1)
        for ii,(seen,kk) in enumerate(zip(raw[0][1].tolist(),nearest.tolist())):
          if seen and initial_guess[ii] is None:initial_guess[ii]=kk
      tb = quat_apply_inverse(d.root_quat_w, obj_pos()[ids, tgt] - d.root_pos_w)  # diagnostics only
      vis = raw[0][1] & alive
      if vis.any():
        est_err.append(torch.norm(raw[0][0] - tb, dim=-1)[vis])
    else:
      objs = stream.update()
    if args.lower:
      objs = objs.clone()
      objs[:,2] -= .008 * objs[:,3]
    if args.aim_dz:
      objs = objs.clone()
      objs[:, 2] -= args.aim_dz * objs[:, 3]
    gyro, acc = imu_noise(imu_s.data.ang_vel_b, imu_s.data.lin_acc_b)
    obs = torch.cat([nz(q_enc[:, obs_ids] - default[:, obs_ids], TN["joint_pos"]), nz(d.joint_vel[:, obs_ids], TN["joint_vel"]),
                     gyro, grav_est.update(gyro, acc).clone(), last_act, objs], -1)
    assert obs.shape[1] == OBS["total_dim"]
    prev_arm = arm_cmd.clone()
    if not VLA or DAG:  # the expert (drives, or labels in DAgger mode)
      a = policy(obs)
      last_act = a.clone()
      exp_arm = arm_cmd + (arm_off + arm_scale * a[:, :9] - arm_cmd).clamp(-arm_step, arm_step)
      if args.grip_slow == 1.0 and GATE_FK is None:
        gc = gc + (a[:, 9:10].clamp(-1, 1) - gc).clamp(-g_step, g_step)
      else:  # Step 30 wrappers (robot side: own command, encoder FK, camera estimate)
        gc_new = gc + (a[:, 9:10].clamp(-1, 1) - gc).clamp(-g_step, g_step * args.grip_slow)
        if GATE_FK is not None:
          site = GATE_FK(obs[:, :17] + default[:, obs_ids])["site"]
          D_EST = torch.norm(site - obs[:, 50:53], dim=-1)
          gc_new = torch.where((D_EST > args.grip_gate)[:, None], torch.minimum(gc_new, gc), gc_new)
        gc = gc_new
      exp_hand = g_open + (gc + 1) * 0.5 * (g_closed - g_open)
    if not VLA:
      arm_cmd = exp_arm
      target = default.clone()
      target[:, arm_ids] = arm_cmd
      target[:, hand_ids] = exp_hand
      off_ = torch.zeros(N, dtype=torch.bool, device=DEV)
      if LK is not None and (args.look != "none" or args.timing in ("fixed", "q27", "q28")):  # hold / look / abstain
        if args.timing == "q27":  # the policy's own measurements: encoder + bias + per-step noise (obs[:, 0], obs[:, 17])
          LK.update(step, dt, obs[:, 0] + default[:, yaw_j], obs[:, 17], stream.tracker.cube.valid,
                    stream.tracker.cube.last_detection_s)
        elif args.timing == "q28":  # as q27, plus the robot's own previous arm command (clearance pose)
          LK.update(step, dt, obs[:, 0] + default[:, yaw_j], obs[:, 17], stream.tracker.cube.valid,
                    stream.tracker.cube.last_detection_s, arm_cmd_prev=prev_arm)
        elif args.timing == "fixed":  # robot side: waist encoder position/velocity, tracker validity + capture stamps
          LK.update(step, dt, q_enc[:, yaw_j], d.joint_vel[:, yaw_j], stream.tracker.cube.valid,
                    stream.tracker.cube.last_detection_s)
        else:
          LK.update_turn(q_enc[:, yaw_j], step, dt)
        arm_cmd, gc, off_ = LK.override(prev_arm, arm_cmd, gc, arm_step)
        if off_.any():
          target[:, arm_ids] = arm_cmd
          target[:, hand_ids] = torch.where(off_[:, None], g_open.expand(N, -1), target[:, hand_ids])
          last_act = torch.where(off_[:, None], torch.cat([((arm_cmd - arm_off) / arm_scale).clamp(-1, 1), gc], -1),
                                 last_act)
      if identity is not None:  # timing audit: identical bookkeeping for legacy and fixed
        newly_ = identity.locked & ~_locked_before
        AUD["lock_step"][newly_] = step
        drive = ~off_
        decided = LK.phase != 0  # phase INIT == 0 in both implementations
        # an estimate of the selected track exists only if the tracker accepted a detection captured after the lock
        since = stream.tracker.cube.last_detection_s >= AUD["lock_step"].double() * dt - 1e-9
        rel = drive & ~AUD["prev_drive"]
        AUD["drive_pre"] += (drive & ~decided).float()
        AUD["drive_stale"] += (drive & identity.locked & ~since).float()
        AUD["releases"] += rel.float()
        AUD["releases_stale"] += (rel & identity.locked & ~(since & stream.tracker.cube.valid)).float()
        AUD["first_drive"] = torch.where(drive & (AUD["first_drive"] < 0), step, AUD["first_drive"])
        AUD["prev_drive"] = drive
      if DONE is not None:  # Step 31A: after the trigger fires, keep the commands it fired on (no new motion)
        new_ = DONE.update(obs, step)
        if HOLD_ARM is None:
          HOLD_ARM, HOLD_GC = arm_cmd.clone(), gc.clone()
        HOLD_ARM = torch.where(new_[:, None], arm_cmd, HOLD_ARM)
        HOLD_GC = torch.where(new_[:, None], gc, HOLD_GC)
        h_ = DONE.fired
        if h_.any():
          arm_cmd = torch.where(h_[:, None], HOLD_ARM, arm_cmd)
          gc = torch.where(h_[:, None], HOLD_GC, gc)
          target[:, arm_ids] = arm_cmd
          target[:, hand_ids] = torch.where(h_[:, None], g_open + (gc + 1) * 0.5 * (g_closed - g_open), target[:, hand_ids])
          last_act = torch.where(h_[:, None], torch.cat([((arm_cmd - arm_off) / arm_scale).clamp(-1, 1), gc], -1), last_act)
    else:  # VLA: image + encoders + instruction -> joint targets (25 Hz chunk, each held for 2 policy steps)
      if step % 2 == 0:
        vla_hist.append(vla_frame())
      k_ = (step - chunk_t0) // 2
      if chunk is None or (pending is None and k_ >= args.exec_h):  # observe now; the reply is usable after the delay
        _t = time.time()
        req = {"q": q_enc[:, rec_ids].cpu().numpy(), "joint_names": names, "instruction": instr,
               "video": np.stack([vla_hist[0], vla_hist[-1]], 1)}
        if args.vla_rtc is not None and chunk is not None:  # the chunk being executed is the inpainting prior
          req["rtc"] = {"prev": {kk: v.cpu().numpy() for kk, v in chunk.items()}, "offset": int(k_), "frozen": delay_f,
                        "overlap": delay_f + int(args.vla_rtc[0]), "ramp": args.vla_rtc[1]}
          if args.vla_delay_samples:
            assert step % 2 == 0
            forecast, err = preview(chunk, k_, delay_f, arm_cmd, hand_cmd, arm_step, hand_step, hand_from)
            forecast_start = step
            corrections.append(err)
            if args.limited:
              full = default[:, None, :].expand(-1, delay_f, -1).clone()
              full[:, :, arm_ids] = forecast[:, :, :9]
              full[:, :, hand_ids] = forecast[:, :, 9:]
              req["rtc"]["limited"] = full[:, :, rec_ids].cpu().numpy()
        reply = vla_query(req)
        vla_times.append(time.time() - _t)
        reply = {kk: torch.tensor(v, device=DEV) for kk, v in reply.items()}
        if chunk is None:  # first chunk: the robot stands still while it is computed
          chunk, chunk_t0 = reply, step
        else:
          pending, pending_t0 = reply, step
          if args.vla_delay_samples:
            raw_delays.append(_jit.choice(delay_ticks))
            cur_delay = max(delay_f, raw_delays[-1])
          else:
            cur_delay = delay_f + (_jit.randint(0, jit_f) if jit_f else 0)
          delays.append(cur_delay)
      if pending is not None and (step - pending_t0) // 2 >= cur_delay:
        old, old_t0, blend_t0 = chunk, chunk_t0, step
        chunk, chunk_t0, pending = pending, pending_t0, None
      k_ = min((step - chunk_t0) // 2, chunk["right_arm"].shape[1] - 1)
      ra, wa, rh = chunk["right_arm"][:, k_], chunk["waist"][:, k_], chunk["right_hand"][:, k_]
      if args.vla_blend and old is not None and (step - blend_t0) // 2 < args.vla_blend:  # cross-fade old -> new
        w = ((step - blend_t0) // 2 + 1) / (args.vla_blend + 1)
        ko = min((step - old_t0) // 2, old["right_arm"].shape[1] - 1)
        ra = (1 - w) * old["right_arm"][:, ko] + w * ra
        wa = (1 - w) * old["waist"][:, ko] + w * wa
        rh = (1 - w) * old["right_hand"][:, ko] + w * rh
      want = torch.cat([wa[:, [0, 2]], ra], -1)  # arm_ids order: waist_yaw, waist_pitch, right arm 7
      arm_cmd = arm_cmd + (want - arm_cmd).clamp(-arm_step, arm_step)  # robot-side rate limiter (as the expert)
      target = default.clone()
      target[:, arm_ids] = arm_cmd
      if args.hand_rate_limit:
        hand_cmd = q_enc[:, hand_ids].clone() if hand_cmd is None else hand_cmd
        before_hand = hand_cmd
        hand_cmd = hand_cmd + (rh[:, hand_from] - hand_cmd).clamp(-hand_step, hand_step)
        target[:, hand_ids] = hand_cmd
      else:
        target[:, hand_ids] = rh[:, hand_from]
      if DAG:
        exp_hand = before_hand + (exp_hand-before_hand).clamp(-hand_step,hand_step)
        label = default.clone()
        label[:, arm_ids] = exp_arm
        label[:, hand_ids] = exp_hand
        on = (step >= dag_step)[:, None]
        arm_cmd = torch.where(on, exp_arm, arm_cmd)
        hand_cmd = torch.where(on,exp_hand,hand_cmd)
        span = g_closed - g_open
        progress = ((hand_cmd-g_open)*span).sum(-1, keepdim=True)/span.square().sum()
        gc = torch.where(on,gc,2*progress.clamp(0,1)-1)
        last_act = torch.where(on,last_act,torch.cat([((arm_cmd-arm_off)/arm_scale).clamp(-1,1),gc],-1))
        target = torch.where(on, label, target)
    if REC and step % 2 == 0:  # 25 Hz: image + encoders at observation time, the command issued after it
      rec["img"].append(torch.from_numpy(vla_hist[-1]) if DAG else vcam.data.output["rgb"][..., :3].to(torch.uint8).cpu())
      rec["q"].append(q_enc[:, rec_ids].cpu())
      rec["cmd"].append(target[:, rec_ids].cpu())  # encoder space (commanded; DAgger: expert's)
    if args.vla_delay_samples and VLA:
      if forecast is not None and not DAG and step % 2 == 0 and step - forecast_start < 2 * delay_f:
        checks.append((torch.cat([arm_cmd, hand_cmd], 1) - forecast[:, (step-forecast_start)//2]).abs().max())
      command_changes.append(target[:, torch.cat([arm_ids, hand_ids])].clone())
    if TR is not None:
      TR["obs"].append(obs.cpu().numpy()); TR["act"].append(last_act.cpu().numpy())
      if args.diag_bodies:  # evaluation only (recorded after use; never read by the controller)
        TR.setdefault("bodies", []).append((d.body_pos_w - origins[:, None]).cpu().numpy().astype(np.float32))
      TR["cmd"].append(target[:, torch.cat([arm_ids, hand_ids])].cpu().numpy())
      TR["q"].append(q_enc[:, obs_ids].cpu().numpy()); TR["gc"].append(gc[:, 0].cpu().numpy())
      TR["phase"].append(LK.phase.cpu().numpy() if LK is not None else np.zeros(N, np.int64))
      TR["locked"].append(identity.locked.cpu().numpy() if identity is not None else np.zeros(N, bool))
      TR["rng"].append(np.frombuffer(torch.cuda.get_rng_state(0).numpy().tobytes(), np.uint8).copy())
    target = target - enc_bias
    for sub in range(TIM["decimation"]):
      target_s = target
      if INTERP:
        w = (sub + 1) / TIM["decimation"]
        target_s = target.clone()
        target_s[:, arm_ids] = prev_target[:, arm_ids] + w * (target[:, arm_ids] - prev_target[:, arm_ids])
      robot.set_joint_position_target(torch.where((sub >= lag)[:, None], target_s, prev_target))
      scene.write_data_to_sim()
      sim.step(render=(sub == TIM["decimation"] - 1))
      scene.update(TIM["physics_dt"])
    prev_target = target

    # ---------------- metrics (simulator state, evaluation only) ----------------
    d = robot.data
    grasp_w = d.body_pos_w[:, wrist_body] + quat_apply(d.body_quat_w[:, wrist_body], grasp_off.expand(N, 3))
    op, pp = obj_pos(), plate_pos()
    cw, pw = op[ids, tgt], pp[ids, tpl]
    rest_z = th + half_h[ids, tgt]
    d_g = torch.norm(grasp_w - cw, dim=-1)
    lift = cw[:, 2] - rest_z
    carried |= (d_g < 0.06) & (lift > 0.03)
    any_lift = ((op[..., 2] - (th[:, None] + half_h)) > 0.03) & active_o
    new_l = alive & (first_lifted < 0) & any_lift.any(1)
    first_lifted[new_l] = any_lift.float().argmax(1)[new_l]
    other_lift = any_lift.clone()
    other_lift[ids, tgt] = False
    grabbed_other |= alive & other_lift.any(1)
    min_dg = torch.where(alive, torch.minimum(min_dg, d_g), min_dg)
    place_z = pw[:, 2] + PLATE_HZ + half_h[ids, tgt]
    d_xy = torch.norm(cw[:, :2] - pw[:, :2], dim=-1)
    on_plate = carried & (d_xy < ph - 0.015) & ((cw[:, 2] - place_z).abs() < 0.012)
    d_all = torch.norm(cw[:, None, :2] - pp[..., :2], dim=-1)  # target object vs every plate
    rest_all = (cw[:, None, 2] - (pp[..., 2] + PLATE_HZ + half_h[ids, tgt][:, None])).abs() < 0.012
    vel_t = torch.norm(torch.stack([o.data.root_lin_vel_w for o in objs_a], 1)[ids, tgt], dim=-1)
    # released on plate k: resting on it, hand away, still (the success test, for every plate)
    on_plate_ever |= ((alive & carried & (d_g > 0.08) & (vel_t < 0.05))[:, None] & (d_all < plate_half - 0.015)
                      & rest_all & (plate_half > 0))
    vel = torch.stack([o.data.root_lin_vel_w for o in objs_a], 1)[ids, tgt]
    succ = on_plate & (d_xy < 0.04) & (d_g > 0.08) & (torch.norm(vel, dim=-1) < 0.05)
    tilt = torch.acos((-d.projected_gravity_b[:, 2]).clamp(-1, 1))
    fell = (d.root_pos_w[:, 2] - origins[:, 2] < 0.55) | (tilt > 0.5)
    dropped = cw[:, 2] < th - 0.05
    ever["grasp_lift"] |= alive & carried
    newly = alive & succ & torch.isnan(t_succ)
    t_succ[newly] = (step + 1) * dt
    ever["success"] |= alive & succ
    ever["fell"] |= alive & fell
    ever["dropped"] |= alive & dropped
    if args.timing == "q28":  # evaluation only: object displacement before handoff / while observing
      disp_ = torch.norm(obj_pos()[..., :2] - start_xy, dim=-1)
      PRE_DISP = torch.where((AUD["first_drive"] < 0)[:, None], torch.maximum(PRE_DISP, disp_), PRE_DISP)
      ob_ = ((LK.phase == LK_TURN) | (LK.phase == LK_SELECT) | (LK.phase == LK_POSE) | (LK.phase == LK_RETURN))
      OBS_DISP = torch.where(ob_[:, None], torch.maximum(OBS_DISP, disp_), OBS_DISP)
    if step == T - 1:
      final_succ = alive & succ
    if TR is not None:  # simulator state: offline diagnosis only
      if args.diag_quat:
        TR.setdefault("obj_q", []).append(torch.stack([a_.data.root_quat_w for a_ in objs_a], 1).cpu().numpy())
        TR.setdefault("root_q", []).append(d.root_quat_w.cpu().numpy())
      if GATE_FK is not None and not VLA:
        TR.setdefault("d_est", []).append(D_EST.cpu().numpy())
      TR["obj_w"].append((op - origins[:, None]).cpu().numpy()); TR["root_w"].append((d.root_pos_w - origins).cpu().numpy())
      TR["carried"].append(carried.cpu().numpy()); TR["d_g"].append(d_g.cpu().numpy()); TR["alive"].append(alive.cpu().numpy())
    TERM_STEP = torch.where(alive & (fell | dropped) & (TERM_STEP < 0), torch.full_like(TERM_STEP, step), TERM_STEP)
    alive &= ~(fell | dropped)
    if args.video and step % 2 == 0:
      rgb = scene["video_cam"].data.output["rgb"][..., :3]
      vr = vcam.data.output["rgb"][..., :3]
      for e_ in frames:
        img = rgb[e_].cpu().numpy().copy()
        ins = vr[e_].cpu().numpy()[::2, ::2]
        img[8:8 + ins.shape[0], -ins.shape[1] - 8:-8] = ins
        frames[e_].append(img)

sim_s = time.time() - t0
moved = torch.norm(obj_pos()[..., :2] - start_xy, dim=-1) > 0.03
moved[ids, tgt] = False
moved &= active_o
res = {k_: float(v.float().mean()) for k_, v in ever.items()}
res["success_at_end"] = float(final_succ.float().mean())
res["other_object_moved_>3cm"] = float(moved.any(1).float().mean())
res["other_object_lifted"] = float(grabbed_other.float().mean())
res["clean_success"] = float((final_succ & ~moved.any(1)).float().mean())
res["reached_<4cm"] = float((min_dg < 0.04).float().mean())
res["target_seen_frac_frames"] = float((seen_frames / max(n_frames, 1)).mean())
res["mask_pixels_at_start_mean"] = mask_px
e_all = torch.cat(est_err) if est_err else torch.zeros(1)
res["target_estimate_err_m"] = {"mean": float(e_all.mean()), "p95": float(e_all.quantile(0.95))}
res["layout_ok"] = float(np.mean([e["layout_ok"] for e in EP]))
res["distractors_dropped_mean"] = float(np.mean([e["n_dropped"] for e in EP]))
res["sim_seconds"] = sim_s
res["env_steps_per_s"] = N * T / sim_s
by = {}
for key, fn in (("n_objects", lambda e: len(e["objects"])), ("n_plates", lambda e: len(e["plates"])),
                ("target_kind", lambda e: [o for o in e["objects"] if o["slot"] == e["target"]][0]["kind"]),
                ("target_colour", lambda e: [o for o in e["objects"] if o["slot"] == e["target"]][0]["colour"])):
  groups = {}
  for i, e in enumerate(EP):
    groups.setdefault(str(fn(e)), []).append(bool(final_succ[i]))
  by[key] = {g: [round(float(np.mean(v)), 3), len(v)] for g, v in sorted(groups.items())}
res["success_by"] = by
placed, lost = ever["success"], ever["success"] & ~final_succ
never = ~ever["success"]
reached = min_dg < 0.04
res["outcome"] = {"placed_and_kept": float(final_succ.float().mean()), "placed_then_lost": float(lost.float().mean()),
                  "never_placed": float(never.float().mean()),
                  "never_placed_by": {  # first matching reason
                    "fell": float((never & ever["fell"]).float().mean()),
                    "lifted_wrong_object_first": float((never & ~ever["fell"] & (first_lifted >= 0) & (first_lifted != tgt)).float().mean()),
                    # a detected lift comes first (reach uses 4 cm, carry allows 6 cm)
                    "lifted_not_placed": float((never & ~ever["fell"] & ~((first_lifted >= 0) & (first_lifted != tgt)) & ever["grasp_lift"]).float().mean()),
                    "reached_not_lifted": float((never & ~ever["fell"] & ~((first_lifted >= 0) & (first_lifted != tgt)) & ~ever["grasp_lift"] & reached).float().mean()),
                    "not_reached": float((never & ~ever["fell"] & ~((first_lifted >= 0) & (first_lifted != tgt)) & ~ever["grasp_lift"] & ~reached).float().mean())},
                  "placed_then_lost_with_fall": float((lost & ever["fell"]).float().mean()),
                  "placed_then_lost_with_drop": float((lost & ever["dropped"]).float().mean())}
if PAIR:
  pr = {"object": {"pairs": 0, "first_lift_target_both": 0, "first_lift_target_one": 0, "same_object_both": 0,
                   "success_both": 0, "success_one": 0},
        "plate": {"pairs": 0, "on_instructed_plate_both": 0, "on_instructed_plate_one": 0, "same_plate_both": 0,
                  "success_both": 0, "success_one": 0}}
  for j in range(0, N, 2):
    a, b = EP[j], EP[j + 1]
    r = pr[a["pair"]["swap"]]
    r["pairs"] += 1
    sc = [bool(final_succ[j]), bool(final_succ[j + 1])]
    r["success_both"] += all(sc)
    r["success_one"] += sum(sc) == 1
    if a["pair"]["swap"] == "object":
      fl = [int(first_lifted[j]), int(first_lifted[j + 1])]
      ok_ = [fl[0] == a["target"], fl[1] == b["target"]]
      r["first_lift_target_both"] += all(ok_)
      r["first_lift_target_one"] += sum(ok_) == 1
      r["same_object_both"] += fl[0] >= 0 and fl[0] == fl[1]
    else:
      ok_ = [bool(on_plate_ever[j, a["target_plate"]]), bool(on_plate_ever[j + 1, b["target_plate"]])]
      r["on_instructed_plate_both"] += all(ok_)
      r["on_instructed_plate_one"] += sum(ok_) == 1
      r["same_plate_both"] += any(bool(on_plate_ever[j, k] and on_plate_ever[j + 1, k]) for k in range(N_PLATE))
  res["pairs"] = pr
if VLA:
  res["vla"] = {"port": args.vla, "exec_h": args.exec_h, "queries": len(vla_times), "query_s_mean": float(np.mean(vla_times)),
                "delay_s": args.vla_delay_s, "delay_chunk_steps": delay_f, "delay_jitter_s": args.vla_delay_jitter_s,
                "delay_steps_mean": float(np.mean(delays)) if delays else 0.0, "blend": args.vla_blend,
                "rtc": args.vla_rtc}
  if args.vla_delay_samples:
    errors = torch.cat(corrections, 1)
    res["commitment"] = dict(ticks=delay_f, limited=args.limited, raw_ticks=raw_delays,
                              preview_error=float(torch.stack(checks).max()) if checks else None,
                              affected=float((errors.amax(2) > 1e-5).float().mean()),
                              mean_max_rad=float(errors.amax(2).mean()))
    delta = torch.stack(command_changes).diff(dim=0).abs().amax(dim=2).cpu().numpy()
    res["vla"].update(delay_s=None, delay_jitter_s=None, measured_steps=timing["steps"],
                      delay_samples=str(args.vla_delay_samples), delay_ticks=delays,
                      command_change_p95_rad=float(np.percentile(delta, 95)))
res.update(layout=args.layout, look_mode=args.look, look=LK.finish() if LK is not None else None, timing=args.timing)
if args.timing in ("q27", "q28") or args.size_rng:
  res.update(stale_first=args.stale_first, size_rng=args.size_rng)
if args.timing == "q28":
  res.update(clear=args.clear, ret=args.ret, recover=args.recover, stay=args.stay, rule=args.rule)
  for i_, e_ in enumerate(EP):
    e_["pre_handoff_disp"] = [round(float(x_), 4) for x_ in PRE_DISP[i_]]
    e_["observe_disp"] = [round(float(x_), 4) for x_ in OBS_DISP[i_]]
if args.grip_slow != 1.0 or args.grip_gate or args.aim_dz:
  res.update(grip_slow=args.grip_slow, grip_gate=args.grip_gate, aim_dz=args.aim_dz)
if args.start_yaw is not None:
  res["start_yaw"] = args.start_yaw
if STRESS:
  res["stress"] = dict(cam_lat_extra=args.cam_lat_extra, latency_steps=_lat, cam_drop=args.cam_drop, occlude=args.occlude,
                       arm_kp_scale=args.arm_kp_scale, light=args.light)
  for i_, e_ in enumerate(EP):
    e_["term_step"] = int(TERM_STEP[i_])
    if OCC_T0 is not None:
      e_["occlude_t0"] = round(float(OCC_T0[i_]), 3)
if DONE is not None:
  res["done_hold"] = DONE.p
  for i_, e_ in enumerate(EP):
    e_["done_step"] = int(DONE.fire_step[i_])
if identity is not None:
  res["timing_audit"] = {k: v.tolist() for k, v in AUD.items() if k != "prev_drive"}
  res["timing_audit_summary"] = {
    "expert_drive_steps_before_first_decision_mean": float(AUD["drive_pre"].mean()),
    "expert_drive_steps_without_estimate_since_lock_mean": float(AUD["drive_stale"].mean()),
    "envs_with_stale_drive": int((AUD["drive_stale"] > 0).sum()),
    "releases_stale": int(AUD["releases_stale"].sum()), "releases": int(AUD["releases"].sum()),
    "first_drive_step_median": float(AUD["first_drive"].float().median())}
if args.save_look and look_imgs:
  from PIL import Image, ImageDraw
  tl = []
  for i_, im_ in look_imgs.items():
    im_ = Image.fromarray(im_); ImageDraw.Draw(im_).text((4, 4), f"e{i_} {EP[i_]['instruction']}", fill=(255, 255, 255)); tl.append(np.asarray(im_))
  while len(tl) % 4: tl.append(np.zeros_like(tl[0]))
  Path(args.save_look).parent.mkdir(parents=True, exist_ok=True)
  Image.fromarray(np.concatenate([np.concatenate(tl[r:r + 4], 1) for r in range(0, len(tl), 4)], 0)).save(args.save_look)
res.update(selection=args.selection,matched_size=args.matched_size,first_estimate=initial_guess,
           decisions=identity.logs if identity else None,select_times=identity.times if identity else None)
res.update(relay=relay_data,challenge=args.challenge,mirror=args.mirror,repeat=args.repeat,lower=args.lower)
res.update(pair=PAIR, hand_rate_limit=args.hand_rate_limit, vla_img_noise=args.vla_img_noise, num_envs=N, noise=args.noise, seed=args.seed, light=args.light, export=str(EXP), hue_tol=args.hue_tol)
for i, e in enumerate(EP):
  e.update(success=bool(final_succ[i]), fell=bool(ever["fell"][i]), other_moved=bool(moved[i].any()),
           t_success=float(t_succ[i]) if not torch.isnan(t_succ[i]) else None, placed_ever=bool(ever["success"][i]),
           lifted=bool(ever["grasp_lift"][i]), dropped=bool(ever["dropped"][i]), first_lifted=int(first_lifted[i]),
           on_plate_ever=[k for k in range(N_PLATE) if bool(on_plate_ever[i, k])], reached=bool(reached[i]))
  for o in e["objects"]:
    o["rgb"] = [round(c, 3) for c in o["rgb"]]
  for p in e["plates"]:
    p["rgb"] = [round(c, 3) for c in p["rgb"]]
print("RESULT " + json.dumps(res))
if REC:
  import imageio
  outd = Path(args.record)
  outd.mkdir(parents=True, exist_ok=True)
  imgs = torch.stack(rec["img"], 1)
  qr, cr = torch.stack(rec["q"], 1).numpy(), torch.stack(rec["cmd"], 1).numpy()
  n_written = 0
  for i in range(N):
    if not bool(final_succ[i]):
      continue
    n_keep = imgs.shape[1] if args.record_tail_s < 0 else min(imgs.shape[1], int((float(t_succ[i]) + args.record_tail_s) / (2 * dt)) + 1)
    takeover = int(dag_step[i]) // 2 if DAG else 0
    s0 = max(0,takeover-20)
    if n_keep - takeover < 40 or (DAG and float(t_succ[i]) <= takeover/25):
      continue
    stem = f"s{args.seed:04d}_e{i:03d}"
    w = imageio.get_writer(str(outd / f"{stem}.mp4"), fps=25, codec="libx264", quality=8, macro_block_size=1,
                           pixelformat="yuv420p")
    for f in imgs[i, s0:n_keep].numpy():
      w.append_data(f)
    w.close()
    np.savez_compressed(outd / f"{stem}.npz", q=qr[i, s0:n_keep].astype(np.float32), cmd=cr[i, s0:n_keep].astype(np.float32))
    meta = dict(EP[i])
    meta.update(fps=25, joint_names=names, n_frames=n_keep - s0, first_frame=s0, noise=args.noise, light=args.light, seed=args.seed,
                record_tail_s=args.record_tail_s, loss_start=takeover-s0, dagger_switch_s=takeover/25 if DAG else None,
                clean=not bool(moved[i].any()), table_rgb=[round(c, 3) for c in table_rgb[i]], expert=str(EXP))
    (outd / f"{stem}.json").write_text(json.dumps(meta))
    n_written += 1
  print(f"recorded {n_written} episodes to {outd}", flush=True)
name = args.name or f"vla_scene_s{args.seed}"
out = ROOT / "output/vla"
out.mkdir(parents=True, exist_ok=True)
(out / f"{name}.json").write_text(json.dumps({"summary": res, "episodes": EP}, indent=1))
if TR is not None:
  _arr = {k: np.stack(v).astype(np.float32) if np.stack(v).dtype == np.float64 else np.stack(v) for k, v in TR.items()}
  _arr.update({"cap_" + k: np.stack(v) if k != "step" else np.array(v) for k, v in TRC.items()})
  _arr.update({"sel_" + k: np.stack(v) if TRH["step"] else np.zeros(0) for k, v in TRH.items()})
  _arr.update(TR0)
  if args.diag_bodies:
    _arr["body_names"] = np.array(robot.body_names)
  if args.timing in ("q27", "q28"):  # the settle filter outputs (recording only)
    _arr.update(look_v_hat=torch.stack(LK.trace["v_hat"]).numpy(), look_p_hat=torch.stack(LK.trace["p_hat"]).numpy())
  np.savez_compressed(out / f"{name}_trace.npz", **_arr)
  print(f"trace written ({len(TR['obs'])} steps)", flush=True)
if args.dump:
  keys_=sorted(DUMP)
  arr={k:np.stack([DUMP[i][k] for i in keys_]) for k in DUMP[keys_[0]]} if keys_ else {}
  np.savez_compressed(out / f"{name}_dump.npz", env=np.array(keys_), **arr)
  print(f"dumped {len(keys_)} envs", flush=True)
if args.video:
  import imageio
  allf = []
  for e_, fr in frames.items():
    allf += fr + [np.zeros_like(fr[0])] * 8
  (ROOT / f"output/video/{name}.mp4").parent.mkdir(parents=True, exist_ok=True)
  imageio.mimsave(str(ROOT / f"output/video/{name}.mp4"), allf, fps=25, macro_block_size=1)
sys.stdout.flush()
os._exit(0)
