"""G1 + Dex3 tabletop pick-and-place: cube from a random spot to a plate at another random spot.

Sim-to-real contract (the actor sees only what the real G1 sees):
  * proprioception: upper-body joint encoders (pos, vel), pelvis IMU (gyro, gravity direction)
  * previous action
  * cube / plate positions from the head-camera perception module (rendered depth + masks,
    corrupted with realistic sensor errors, 25 Hz, 20-80 ms latency, hold-last-estimate)
Everything else (true object poses, contacts, table height) is critic/reward only.
"""

from __future__ import annotations

import math

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import CameraSensorCfg, ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from g1pp import robot as R
from g1pp.tasks.pick_place import mdp
from g1pp.tasks.pick_place.mdp.scene import cube_spec, plate_spec, pusher_spec, table_spec
from mjlab.managers.curriculum_manager import CurriculumTermCfg

CAM_W, CAM_H = 128, 72  # 16:9 like the D435 colour stream; fovy 42 deg -> ~69 deg horizontal
CAM_FOVY = 42.0

# Random spawn area (pelvis frame at reset, metres). Cube yaw is uniform, plate yaw within ±0.4 rad, and the cube and
# plate are at least `min_separation` apart.
NARROW_LAYOUT = dict(cube_x=(0.27, 0.40), cube_y=(-0.30, 0.02), plate_x=(0.30, 0.40), plate_y=(-0.30, 0.02))
WIDE_LAYOUT = dict(cube_x=(0.25, 0.45), cube_y=(-0.38, 0.10), plate_x=(0.30, 0.45), plate_y=(-0.38, 0.10))
LAYOUT = WIDE_LAYOUT  # v4+: wider random area (v1-v3 used NARROW_LAYOUT)

# v6+: speed limits (rad/s) of the commanded joint targets; the same limiter runs on the robot.
# Right arm hanging at the side, mirroring the left arm of the stand keyframe (robot.py): the pose the real G1 is in
# when the policy is switched on without a move-to-ready script.
ARM_DOWN = {"right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": -0.25, "right_elbow_joint": 1.2}
ARM_MAX_VEL = {"waist_yaw_joint": 0.5, "waist_pitch_joint": 0.3, r"right_(shoulder|elbow).*": 1.0, r"right_wrist_.*": 1.5}

UPPER_BODY_OBS_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") + R.RIGHT_ARM_JOINTS + R.RIGHT_HAND_JOINTS
POLICY_JOINTS = ("waist_yaw_joint", "waist_pitch_joint") + R.RIGHT_ARM_JOINTS
HELD_JOINTS = (
  r".*_hip_.*_joint", r".*_knee_joint", r".*_ankle_.*_joint", "waist_roll_joint",
  r"left_shoulder_.*_joint", "left_elbow_joint", r"left_wrist_.*_joint", r"left_hand_.*_joint",
)


def _arm_action_scale() -> dict[str, float]:
  import re
  out = {}
  for j in POLICY_JOINTS:
    for pat, s in R.ARM_ACTION_SCALE.items():
      if re.fullmatch(pat, j):
        out[j] = s
  assert len(out) == len(POLICY_JOINTS), out
  return out


# v17 camera realism: auto-exposure settles over 1-6 frames, motion blur up to 30 % of the previous frame, low-frequency
# depth bias up to 6 mm at 1 m (scaled by z^2, D435-like)
CAMERA_EXTRA = {"ae_lag_frames": (1.0, 6.0), "motion_blur_max": 0.3, "depth_warp_max": 0.006}


def make_env_cfg(play: bool = False, num_envs: int = 4096, push_level: int | None = None,
                 p_static: float = 0.3, body_safety: float = 0.0, realism: bool = False,
                 secure_grasp: float = 0.0, dyn_dr: bool = False, topple: float = 0.0,
                 topple_contact: float = 0.0, p_cylinder: float | None = None, keep_orient: float = 0.0,
                 tilt_held: float = 0.0, shape_obs: bool = False) -> ManagerBasedRlEnvCfg:
  """push_level: None = adaptive curriculum from level 1 (training); k = fixed level k (evaluation; 0 = no pushes).
  body_safety: weight scale of the v15 penalties on right-arm/own-body contact and saturated arm torque (0 = off).
  The v16 pusher-clearance penalty was tried and removed (NOTES 2f); the pusher withdrawal stays as an eval option.
  realism (v17, NOTES 2g): camera auto-exposure lag / motion blur / depth warp, blocks + cylinders of varied size,
  varied plate size, and mid-carry slips the policy must recover from (all world-side; the actor inputs are unchanged).
  secure_grasp (v18, NOTES 2g): weight scale of the reward-only `close_far` / `grasp_slip` penalties (0 = terms absent).
  dyn_dr (stage 4b, NOTES 2g): wider arm / hand dynamics randomisation (PD gains, joint friction, armature, damping) so a
  recurrent policy cannot rely on MuJoCo's exact joint response (world-side only; default off = unchanged).
  topple / topple_contact (v19, NOTES step30-p2): weight scales of the reward-only `topple` (object tilt change before
  carry) and `contact_high` (finger contact high on a standing object) penalties (0 = terms absent).
  p_cylinder: share of cylinders in the realism world (None = 0.35, the v17 value).
  keep_orient / tilt_held (v20, NOTES step43): training rewards only. Success needs the object within `keep_orient`
  rad of its spawn orientation; `tilt_held` penalises tilting it in the hand.
  shape_obs (v20): perception.SHAPE_DIM more actor inputs from the same colour mask and depth image
  (perception.masked_shape), appended after `objects` (63 -> 93)."""
  upper =SceneEntityCfg("robot", joint_names=UPPER_BODY_OBS_JOINTS)
  policy_joints = SceneEntityCfg("robot", joint_names=POLICY_JOINTS)

  ##
  # Sensors.
  ##
  head_cam = CameraSensorCfg(
    name="head_cam",
    camera_name="robot/d435",
    width=CAM_W,
    height=CAM_H,
    data_types=("rgb", "depth"),  # raw sensor images only (no simulator segmentation)
    # props (group 0) + robot collision primitives (group 3): the arm/hand occlude the objects. The
    # primitives are a slightly conservative stand-in for the meshes and ray-trace much faster.
    enabled_geom_groups=(0, 3),
    use_textures=False,
    use_shadows=True,  # the key light casts shadows (cube on table, arm over the scene)
  )
  thumb_cube = ContactSensorCfg(
    name="thumb_cube",
    primary=ContactMatch(mode="geom", pattern=r"right_hand_thumb_[12]_collision\d*", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="cube", entity="cube"),
    fields=("found",),
    reduce="none",
  )
  fingers_cube = ContactSensorCfg(
    name="fingers_cube",
    primary=ContactMatch(mode="geom", pattern=r"right_hand_(index|middle)_[01]_collision\d*", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="cube", entity="cube"),
    fields=("found",),
    reduce="none",
  )
  palm_cube = ContactSensorCfg(
    name="palm_cube",
    primary=ContactMatch(mode="geom", pattern=r"right_hand_palm_collision", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="cube", entity="cube"),
    fields=("found",),
    reduce="none",
  )
  arm_table = ContactSensorCfg(
    name="arm_table",
    primary=ContactMatch(mode="subtree", pattern="right_elbow_link", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="table", entity="table"),
    fields=("found", "force"),
    reduce="netforce",
  )
  # v15: right arm / hand pressing on the robot's own body (torso, pelvis, legs). Arm-arm contacts do not exist (contype).
  arm_body = ContactSensorCfg(
    name="arm_body",
    primary=ContactMatch(mode="subtree", pattern="right_shoulder_pitch_link", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="netforce",
  )

  ##
  # Observations.
  ##
  actor_terms = {
    "joint_pos": ObservationTermCfg(func=base_mdp.joint_pos_rel, params={"asset_cfg": upper, "biased": True},
                                    noise=Unoise(n_min=-0.01, n_max=0.01)),
    "joint_vel": ObservationTermCfg(func=base_mdp.joint_vel_rel, params={"asset_cfg": upper},
                                    noise=Unoise(n_min=-0.3, n_max=0.3)),
    # raw gyro + accelerometer -> gravity estimate (g1pp/imu.py); bias + noise inside the term
    "imu": ObservationTermCfg(func=mdp.imu, params={"add_noise": True}),
    "last_action": ObservationTermCfg(func=base_mdp.last_action),
    "objects": ObservationTermCfg(
      func=mdp.object_perception,
      params={
        "sensor_name": "head_cam",
        "nominal_fovy": CAM_FOVY,
        "add_noise": True,
        "frame_period": 2,
        "latency_steps": (1, 4),
        "cube_velocity": True,
      },
    ),
  }
  critic_terms = {
    "joint_pos": ObservationTermCfg(func=base_mdp.joint_pos_rel, params={"asset_cfg": upper}),
    "joint_vel": ObservationTermCfg(func=base_mdp.joint_vel_rel, params={"asset_cfg": upper}),
    "imu_gyro": ObservationTermCfg(func=base_mdp.base_ang_vel),
    "imu_gravity": ObservationTermCfg(func=base_mdp.projected_gravity),
    "priv": ObservationTermCfg(func=mdp.priv_object_state),
    "push": ObservationTermCfg(func=mdp.priv_push_state),  # v13: what the person moving the cube is doing
  }
  observations = {
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=not play),
    "critic": ObservationGroupCfg(critic_terms, enable_corruption=False),
  }

  ##
  # Actions: [waist yaw, waist pitch, 7 right arm] joint targets + 1 grasp command.
  ##
  actions = {
    "arm": mdp.RateLimitedJointPositionActionCfg(entity_name="robot", actuator_names=POLICY_JOINTS,
                                                 scale=_arm_action_scale(), use_default_offset=True,
                                                 preserve_order=True, max_vel=dict(ARM_MAX_VEL),
                                                 speed_scale=(0.5, 1.0),  # v11: run slower on the robot
                                                 interpolate=True),  # v11b: 500 Hz linear targets (robot does the same)
    "grasp": mdp.GraspSynergyActionCfg(entity_name="robot", joint_names=R.RIGHT_HAND_JOINTS,
                                       open_pos=R.RIGHT_HAND_OPEN, closed_pos=R.RIGHT_HAND_CLOSED,
                                       rate_scale=(0.7, 1.3), finger_offset=0.05),  # v11 grasp DR
    # v11: the legs emulate a random balance controller each episode (stiff stand ... IMU ankle feedback, body
    #      reaction either way, 0-10 ms delay); the real robot runs Unitree's controller instead. Signs checked in
    #      scripts/dev/check_balance.py (pitch +: end tilt 0.90 -> 0.62 deg; pitch -: 25% falls).
    "hold": mdp.HoldJointsActionCfg(entity_name="robot", joint_names=HELD_JOINTS, balance=True,
                                    ankle_pitch_kp=(0.0, 0.8), ankle_pitch_kd=(0.0, 0.08),
                                    ankle_roll_kp=(0.0, 0.8), ankle_roll_kd=(0.0, 0.08),
                                    hip_pitch_kp=(-0.3, 0.3), delay_steps=(0, 5)),
  }

  ##
  # Events (reset + domain randomisation).
  ##
  events = {
    "reset_robot_base": EventTermCfg(
      func=base_mdp.reset_root_state_uniform, mode="reset",
      params={"pose_range": {"x": (-0.02, 0.02), "y": (-0.03, 0.03), "yaw": (-0.12, 0.12)}, "velocity_range": {}},
    ),
    # all joints to the keyframe first, then noise on the policy joints only
    "reset_robot_joints": EventTermCfg(
      func=base_mdp.reset_joints_by_offset, mode="reset",
      params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0),
              "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    # realistic start (v7b): arm hanging at the side (Unitree stand) or near the ready pose; ±0.05 noise, at rest
    "reset_arm_start": EventTermCfg(
      func=mdp.reset_arm_start, mode="reset",
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=("waist_yaw_joint", "waist_pitch_joint") + R.RIGHT_ARM_JOINTS),
              "down": ARM_DOWN, "p_down": 0.5, "ready_max": 0.1, "noise": 0.05},
    ),
    "reset_layout": EventTermCfg(func=mdp.reset_layout, mode="reset", params=dict(LAYOUT)),
    # --- physics DR (startup: one sample per env) ---
    "cube_size": EventTermCfg(func=dr.geom_size, mode="startup",
                              params={"asset_cfg": SceneEntityCfg("cube", geom_names=("cube_geom",)), "ranges": (0.9, 1.1),
                                      "operation": "scale"}),
    "cube_mass": EventTermCfg(func=dr.body_mass, mode="startup",
                              params={"asset_cfg": SceneEntityCfg("cube", body_names=("cube",)), "ranges": (0.03, 0.25),  # v11: was 0.04-0.2
                                      "operation": "abs"}),
    "cube_friction": EventTermCfg(func=dr.geom_friction, mode="startup",
                                  params={"asset_cfg": SceneEntityCfg("cube", geom_names=(".*",)), "ranges": (0.3, 1.2),  # v11: was 0.5
                                          "operation": "abs", "axes": [0]}),
    "hand_friction": EventTermCfg(func=dr.geom_friction, mode="startup",
                                  params={"asset_cfg": SceneEntityCfg("robot", geom_names=(r"right_hand_.*_collision\d*",)),
                                          "ranges": (0.4, 1.4), "operation": "abs", "axes": [0]}),  # v11: was 0.6-1.4
    "pd_gains": EventTermCfg(func=dr.pd_gains, mode="startup",
                             params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_BODY_OBS_JOINTS[:-len(R.RIGHT_HAND_JOINTS)]),
                                     "kp_range": (0.85, 1.15), "kd_range": (0.85, 1.15), "operation": "scale"}),
    # v11 grasp DR: Dex3 finger gains +-30%, contact softness on the cube and the fingers
    "hand_gains": EventTermCfg(func=dr.pd_gains, mode="startup",
                               params={"asset_cfg": SceneEntityCfg("robot", joint_names=R.RIGHT_HAND_JOINTS),
                                       "kp_range": (0.7, 1.3), "kd_range": (0.7, 1.3), "operation": "scale"}),
    "contact_softness": EventTermCfg(func=mdp.contact_softness, mode="startup",
                                     params={"asset_cfgs": (SceneEntityCfg("cube", geom_names=(".*",)),
                                                            SceneEntityCfg("robot", geom_names=(r"right_hand_.*_collision\d*",))),
                                             "timeconst": (0.004, 0.03)}),
    "joint_friction": EventTermCfg(func=dr.joint_friction, mode="startup",
                                   params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_BODY_OBS_JOINTS),
                                           "ranges": (0.0, 0.05), "operation": "abs"}),
    "encoder_bias": EventTermCfg(func=dr.encoder_bias, mode="startup",
                                 params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_BODY_OBS_JOINTS),
                                         "bias_range": (-0.015, 0.015)}),
    "torso_com": EventTermCfg(func=dr.body_com_offset, mode="startup",
                              params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link", "pelvis")),
                                      "ranges": (-0.02, 0.02), "operation": "add"}),
    # --- v10 balance DR: the stand (the real robot's balance controller), feet contact and mass distribution
    #     differ between engines and from the real robot (Isaac zero-shot fell 6-9%, MuJoCo <=1.2%) ---
    "torso_mass": EventTermCfg(func=dr.body_mass, mode="startup",
                               params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link", "pelvis")),
                                       "ranges": (0.9, 1.2), "operation": "scale"}),
    "leg_gains": EventTermCfg(func=dr.pd_gains, mode="startup",
                              params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r".*_hip_.*", r".*_knee_joint",
                                                                                         r".*_ankle_.*", "waist_roll_joint")),
                                      "kp_range": (0.6, 1.3), "kd_range": (0.6, 1.3), "operation": "scale"}),  # v11: was 0.75-1.25
    "foot_friction": EventTermCfg(func=dr.geom_friction, mode="startup",
                                  params={"asset_cfg": SceneEntityCfg("robot", geom_names=(r".*_foot\d_collision",)),
                                          "ranges": (0.4, 1.2), "operation": "abs", "axes": [0]}),
    # --- camera DR: the real camera's extrinsic/intrinsic differ from the nominal calibration the
    #     perception module assumes (mount tolerance, recalibration error) ---
    "cam_pos": EventTermCfg(func=dr.cam_pos, mode="startup",
                            params={"asset_cfg": SceneEntityCfg("robot", camera_names=("d435",)), "ranges": (-0.008, 0.008),  # v11: residual after hand-eye calibration
                                    "operation": "add"}),
    "cam_quat": EventTermCfg(func=dr.cam_quat, mode="startup",
                             params={"asset_cfg": SceneEntityCfg("robot", camera_names=("d435",)),
                                     "roll_range": (-0.02, 0.02), "pitch_range": (-0.02, 0.02), "yaw_range": (-0.02, 0.02)}),  # v11: was 0.015
    "cam_fovy": EventTermCfg(func=dr.cam_fovy, mode="startup",
                             params={"asset_cfg": SceneEntityCfg("robot", camera_names=("d435",)),
                                     "ranges": (CAM_FOVY - 1.0, CAM_FOVY + 1.0), "operation": "abs"}),
    # --- appearance DR (raw colour image; the robot's own colour thresholds must cope). Real setup constraint: the
    #     cube is red, the plate blue, nothing else in view is strongly red or blue. ---
    "color_cube": EventTermCfg(func=mdp.geom_color_hsv, mode="reset",
                               params={"asset_cfg": SceneEntityCfg("cube", geom_names=("cube_geom", "cyl_geom")),
                                       "hue": (-15.0, 15.0), "sat": (0.3, 0.95), "val": (0.45, 0.95)}),  # v12: was ±12 / 0.55 / 0.55
    #   (Isaac renders cubes paler; MuJoCo with sat 0.3-0.6 reproduced Isaac's noise case: seen at start 59%, success
    #   if not seen 44%. Pale cubes make detection patchy so the policy learns to cope with it.)
    "color_plate": EventTermCfg(func=mdp.geom_color_hsv, mode="reset",
                                params={"asset_cfg": SceneEntityCfg("plate", geom_names=("plate_geom",)),
                                        "hue": (212.0, 240.0), "sat": (0.6, 0.95), "val": (0.55, 0.95)}),
    "color_table": EventTermCfg(func=mdp.geom_color_hsv, mode="reset",
                                params={"asset_cfg": SceneEntityCfg("table", geom_names=("table_top",)),
                                        "hue": (30.0, 60.0), "sat": (0.0, 0.35), "val": (0.3, 0.95)}),
    # robot: silver / grey / black parts (rendered collision primitives)
    "color_robot": EventTermCfg(func=mdp.geom_color_hsv, mode="reset",
                                params={"asset_cfg": SceneEntityCfg("robot", geom_names=(r".*_collision\d*",)),
                                        "hue": (0.0, 360.0), "sat": (0.0, 0.08), "val": (0.1, 0.85), "per_geom": True}),
    "lighting": EventTermCfg(func=mdp.lighting, mode="reset", params={}),
    # --- v13: a person / stick pushes the cube while the robot reaches (world only; see mdp/pusher.py) ---
    "reset_pusher": EventTermCfg(func=mdp.reset_pusher, mode="reset",
                                 params={"layout": {"cube_x": LAYOUT["cube_x"], "cube_y": LAYOUT["cube_y"]},
                                         "p_static": p_static, "fixed_stage": push_level is not None}),
    "pusher_color": EventTermCfg(func=mdp.pusher_color, mode="reset",
                                 params={"asset_cfg": SceneEntityCfg("pusher", geom_names=("pusher_geom",))}),
    "pusher_size": EventTermCfg(func=dr.geom_size, mode="startup",
                                params={"asset_cfg": SceneEntityCfg("pusher", geom_names=("pusher_geom",)),
                                        "ranges": (0.7, 1.4), "operation": "scale"}),
    "cube_pusher": EventTermCfg(func=mdp.cube_pusher, mode="step", params={}),  # key-light direction, intensity, tint, glare
    # --- disturbances ---
    # v10: stronger, with roll/pitch kicks (Isaac falls: the robot tipped back while the arm swung forward)
    "push": EventTermCfg(func=base_mdp.push_by_setting_velocity, mode="interval", interval_range_s=(3.0, 6.0),
                         params={"velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-0.2, 0.2),
                                                    "roll": (-0.3, 0.3), "pitch": (-0.3, 0.3)}}),
  }

  ##
  # Rewards.
  ##
  rewards = {
    "reach": RewardTermCfg(func=mdp.reach, weight=1.0, params={"std": 0.1}),
    "reach_fine": RewardTermCfg(func=mdp.reach_fine, weight=1.0, params={"std": 0.02}),  # v12: centred grasp
    "grasp": RewardTermCfg(func=mdp.grasp, weight=1.0),
    "lift": RewardTermCfg(func=mdp.lift, weight=3.0, params={"height": 0.06}),
    "transport": RewardTermCfg(func=mdp.transport, weight=3.0, params={"std": 0.15}),
    "transport_fine": RewardTermCfg(func=mdp.transport_fine, weight=3.0, params={"std": 0.03}),
    "lower": RewardTermCfg(func=mdp.lower, weight=3.0, params={"std": 0.04}),
    "release": RewardTermCfg(func=mdp.release, weight=3.0),
    "success": RewardTermCfg(func=mdp.success, weight=12.0),
    # regularisation
    "action_rate": RewardTermCfg(func=base_mdp.action_rate_l2, weight=-0.1),  # v5: was -0.02 (jerky)
    "joint_vel": RewardTermCfg(func=mdp.joint_vel_l2_subset, weight=-1e-2, params={"asset_cfg": policy_joints}),  # v5: was -2e-3
    # v11: physical joint speed above 1.2x the target-speed limit (p99 was ~1.5x the limit in v10)
    "joint_speed_excess": RewardTermCfg(func=mdp.joint_speed_excess, weight=-1.0,
                                        params={"asset_cfg": policy_joints, "max_vel": dict(ARM_MAX_VEL), "factor": 1.2}),
    "joint_limits": RewardTermCfg(func=base_mdp.joint_pos_limits, weight=-5.0, params={"asset_cfg": policy_joints}),
    "pelvis_tilt": RewardTermCfg(func=mdp.pelvis_tilt_l2, weight=-30.0),  # v10: was -5 (keep balance margin)
    "arm_table": RewardTermCfg(func=mdp.arm_table_force, weight=-0.5, params={"sensor_name": "arm_table"}),
    # v15 (reward only, sim contact/torque): v13 pressed its upper arm on the torso with the shoulder roll at its
    # 25 Nm limit for seconds (scripts/dev/check_safety.py). Penalise any arm-body force and torques near the limit.
    "arm_body": RewardTermCfg(func=mdp.arm_table_force, weight=-1.0 * body_safety,
                              params={"sensor_name": "arm_body", "threshold": 2.0}),
    "torque_sat": RewardTermCfg(func=mdp.torque_saturation, weight=-20.0 * body_safety,
                                params={"asset_cfg": policy_joints, "frac": 0.7}),
    "plate_shift": RewardTermCfg(func=mdp.plate_shift_l1, weight=-5.0),
    "terminated": RewardTermCfg(func=base_mdp.is_terminated, weight=-50.0),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
    "robot_fell": TerminationTermCfg(func=mdp.robot_fell),
    "cube_dropped": TerminationTermCfg(func=mdp.cube_dropped),
    "nan": TerminationTermCfg(func=base_mdp.nan_detection),
  }

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=num_envs,
      env_spacing=2.5,
      entities={
        "robot": R.get_g1_dex3_cfg(),
        "table": EntityCfg(spec_fn=table_spec),
        "cube": EntityCfg(spec_fn=cube_spec),
        "plate": EntityCfg(spec_fn=plate_spec),
        "pusher": EntityCfg(spec_fn=pusher_spec),
      },
      sensors=(head_cam, thumb_cube, fingers_cube, palm_cube, arm_table, arm_body),
    ),
    observations=observations,
    actions=actions,
    commands={},
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum={"push": CurriculumTermCfg(
      func=mdp.push_curriculum,
      params={"p_static": p_static, "start_level": 1 if push_level is None else push_level,
              "max_level": mdp.pusher.MAX_LEVEL if push_level is None else push_level})},
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot", body_name="torso_link",
      distance=1.6, elevation=-25.0, azimuth=200.0,
    ),
    sim=SimulationCfg(
      nconmax=96,
      njmax=500,
      # 2 ms: the stiff stand-in for the balance controller (and the light Dex3 fingers) integrate
      # unstably at 5 ms (scripts/dev/stand_grid2.py).
      # Pyramidal friction cones (MuJoCo's default) are ~2x cheaper than elliptic on 4096 worlds.
      mujoco=MujocoCfg(timestep=0.002, iterations=10, ls_iterations=20, impratio=1.0, cone="pyramidal"),
    ),
    decimation=10,  # 50 Hz policy
    episode_length_s=12.0,
  )

  if secure_grasp > 0.0:
    cfg.rewards["close_far"] = RewardTermCfg(func=mdp.close_far, weight=-2.0 * secure_grasp, params={"dist": 0.035})
    cfg.rewards["grasp_slip"] = RewardTermCfg(func=mdp.grasp_slip, weight=-20.0 * secure_grasp, params={"max_lift": 0.03})
  if topple > 0.0:
    cfg.rewards["topple"] = RewardTermCfg(func=mdp.topple, weight=-2.0 * topple)
  if topple_contact > 0.0:
    cfg.rewards["contact_high"] = RewardTermCfg(func=mdp.contact_high, weight=-1.0 * topple_contact)
  if tilt_held > 0.0:
    cfg.rewards["tilt_held"] = RewardTermCfg(func=mdp.tilt_held, weight=-2.0 * tilt_held)
  if keep_orient > 0.0:
    cfg.events["require_orientation"] = EventTermCfg(func=mdp.require_orientation, mode="startup",
                                                     params={"max_tilt": keep_orient})
  if shape_obs:
    actor_terms["objects"].params["shape"] = True
    actor_terms["shape"] = ObservationTermCfg(func=mdp.object_shape)
  if realism:
    ev = cfg.events
    ev.pop("cube_size")
    ev["object_shapes"] = EventTermCfg(func=mdp.object_shapes, mode="startup",
                                       params={"cube_cfg": SceneEntityCfg("cube", geom_names=("cube_geom", "cyl_geom")),
                                               "plate_cfg": SceneEntityCfg("plate", geom_names=("plate_geom",))})
    if p_cylinder is not None:
      ev["object_shapes"].params["p_cylinder"] = p_cylinder
    ev["reset_pusher"].params["slip_p"] = 0.25
    actor_terms["objects"].params["camera_extra"] = CAMERA_EXTRA
  if dyn_dr:
    ev = cfg.events
    ev["pd_gains"].params.update(kp_range=(0.6, 1.4), kd_range=(0.6, 1.4))
    ev["hand_gains"].params.update(kp_range=(0.5, 1.5), kd_range=(0.5, 1.5))
    ev["joint_friction"].params["ranges"] = (0.0, 0.15)
    ev["joint_armature"] = EventTermCfg(func=dr.joint_armature, mode="startup",
                                        params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_BODY_OBS_JOINTS),
                                                "ranges": (0.5, 2.0), "operation": "scale"})
    ev["joint_damping"] = EventTermCfg(func=dr.joint_damping, mode="startup",
                                       params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_BODY_OBS_JOINTS),
                                               "ranges": (0.0, 0.3), "operation": "add"})
  if play:
    cfg.episode_length_s = 12.0
    cfg.events.pop("push", None)
  return cfg


__all__ = ["make_env_cfg", "CAM_W", "CAM_H", "CAM_FOVY", "math"]
