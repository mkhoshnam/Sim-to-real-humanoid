"""G1 + Dex3 turns a two-position selector switch to the commanded position, learned end to end (PPO).

The same recipe and the same rule as the pick-and-place task: the actor sees only what the real G1 has (encoders, IMU,
its own last action, the operator's command, and the switch as estimated from the head camera by
``g1pp.switch_perception``); the critic and the rewards may use the simulator's state. The legs are held by the same
emulated balance controller; arm and all seven finger joints are the policy's.

Every episode: switch position, height and panel direction, the lever's start position, the snap strength, colours,
light, camera errors and robot dynamics are drawn at random.
"""

from __future__ import annotations

import dataclasses

from mjlab.actuator import BuiltinMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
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
from g1pp.tasks.pick_place import mdp as pp
from g1pp.tasks.pick_place.env_cfg import (ARM_DOWN, ARM_MAX_VEL, CAMERA_EXTRA, HELD_JOINTS, POLICY_JOINTS,
                                           UPPER_BODY_OBS_JOINTS, _arm_action_scale)
from g1pp.tasks.switch import mdp

CAM_W, CAM_H = 160, 90  # the lever is 1.4 cm wide: about 4 pixels at arm's length
CAM_FOVY = 42.0

# switch position in the world, the robot standing at the origin facing +x (metres / radians)
LAYOUT = dict(x=(0.28, 0.40), y=(-0.20, 0.05), z=(0.86, 1.02), yaw=(-0.25, 0.25), roll=(-0.05, 0.05),
              pitch=(-0.12, 0.12), detent=(0.15, 0.35))

# the hand waits low and half curled: clear of a panel 28 cm ahead
ARM_READY = {"right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": -0.3, "right_elbow_joint": 0.8}
HAND_READY = dict(zip(R.RIGHT_HAND_JOINTS, (0.0, -0.3, -0.6, 0.6, 0.6, 0.6, 0.6)))
# finger motor gains while working a switch (the Dex3 command carries kp and kd); the torque limits stay the motors'
FINGER_KP, FINGER_KD = 8.0, 0.3


def robot_cfg() -> EntityCfg:
  cfg = R.get_g1_dex3_cfg()
  joints = dict(R.STAND_KEYFRAME.joint_pos)
  joints.update(ARM_READY)
  joints.update(HAND_READY)
  cfg.init_state = EntityCfg.InitialStateCfg(pos=R.STAND_KEYFRAME.pos, joint_pos=joints, joint_vel={".*": 0.0})
  acts = tuple(dataclasses.replace(a, stiffness=FINGER_KP, damping=FINGER_KD) if a in R._DEX3 else a
               for a in cfg.articulation.actuators)
  cfg.articulation = dataclasses.replace(cfg.articulation, actuators=acts)
  return cfg


def switch_cfg() -> EntityCfg:
  return EntityCfg(spec_fn=mdp.switch_spec, articulation=EntityArticulationInfoCfg(
    actuators=(BuiltinMotorActuatorCfg(target_names_expr=("turn",), effort_limit=1.0),)))


def make_env_cfg(play: bool = False, num_envs: int = 4096) -> ManagerBasedRlEnvCfg:
  upper = SceneEntityCfg("robot", joint_names=UPPER_BODY_OBS_JOINTS)
  policy_joints = SceneEntityCfg("robot", joint_names=POLICY_JOINTS)
  hand = SceneEntityCfg("robot", joint_names=R.RIGHT_HAND_JOINTS)

  head_cam = CameraSensorCfg(name="head_cam", camera_name="robot/d435", width=CAM_W, height=CAM_H,
                             data_types=("rgb", "depth"), enabled_geom_groups=(0, 3), use_textures=False,
                             use_shadows=True)
  arm_panel = ContactSensorCfg(
    name="arm_panel",
    primary=ContactMatch(mode="subtree", pattern="right_shoulder_pitch_link", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="panel", entity="switch"),
    fields=("found", "force"), reduce="netforce")
  arm_body = ContactSensorCfg(
    name="arm_body",
    primary=ContactMatch(mode="subtree", pattern="right_shoulder_pitch_link", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"), reduce="netforce")

  actor_terms = {
    "joint_pos": ObservationTermCfg(func=base_mdp.joint_pos_rel, params={"asset_cfg": upper, "biased": True},
                                    noise=Unoise(n_min=-0.01, n_max=0.01)),
    "joint_vel": ObservationTermCfg(func=base_mdp.joint_vel_rel, params={"asset_cfg": upper},
                                    noise=Unoise(n_min=-0.3, n_max=0.3)),
    "imu": ObservationTermCfg(func=pp.imu, params={"add_noise": True}),  # before "switch": gives it the up direction
    "last_action": ObservationTermCfg(func=base_mdp.last_action),
    "command": ObservationTermCfg(func=mdp.switch_command),
    "switch": ObservationTermCfg(func=mdp.switch_estimate, params={
      "sensor_name": "head_cam", "nominal_fovy": CAM_FOVY, "frame_period": 2, "latency_steps": (1, 4),
      "camera_extra": CAMERA_EXTRA}),
  }
  critic_terms = {
    "joint_pos": ObservationTermCfg(func=base_mdp.joint_pos_rel, params={"asset_cfg": upper}),
    "joint_vel": ObservationTermCfg(func=base_mdp.joint_vel_rel, params={"asset_cfg": upper}),
    "imu_gyro": ObservationTermCfg(func=base_mdp.base_ang_vel),
    "imu_gravity": ObservationTermCfg(func=base_mdp.projected_gravity),
    "priv": ObservationTermCfg(func=mdp.priv_switch_state),
  }
  observations = {
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=not play),
    "critic": ObservationGroupCfg(critic_terms, enable_corruption=False),
  }

  # 9 arm targets (waist yaw/pitch + right arm) + 7 finger targets, all speed-limited as on the robot
  actions = {
    "arm": pp.RateLimitedJointPositionActionCfg(entity_name="robot", actuator_names=POLICY_JOINTS,
                                                scale=_arm_action_scale(), use_default_offset=True,
                                                preserve_order=True, max_vel=dict(ARM_MAX_VEL),
                                                speed_scale=(0.5, 1.0), interpolate=True),
    "hand": pp.RateLimitedJointPositionActionCfg(entity_name="robot", actuator_names=R.RIGHT_HAND_JOINTS, scale=0.8,
                                                 use_default_offset=True, preserve_order=True,
                                                 max_vel={r"right_hand_.*": 4.0}, speed_scale=(0.7, 1.0),
                                                 interpolate=True),
    "hold": pp.HoldJointsActionCfg(entity_name="robot", joint_names=HELD_JOINTS, balance=True,
                                   ankle_pitch_kp=(0.0, 0.8), ankle_pitch_kd=(0.0, 0.08),
                                   ankle_roll_kp=(0.0, 0.8), ankle_roll_kd=(0.0, 0.08),
                                   hip_pitch_kp=(-0.3, 0.3), delay_steps=(0, 5)),
    "detent": mdp.SwitchDetentActionCfg(entity_name="switch"),
  }

  events = {
    # where the robot ended up in front of the panel (the walking policy is not exact)
    "reset_robot_base": EventTermCfg(
      func=base_mdp.reset_root_state_uniform, mode="reset",
      params={"pose_range": {"x": (-0.02, 0.02), "y": (-0.03, 0.03), "yaw": (-0.12, 0.12)}, "velocity_range": {}}),
    "reset_robot_joints": EventTermCfg(
      func=base_mdp.reset_joints_by_offset, mode="reset",
      params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0),
              "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))}),
    "reset_arm_start": EventTermCfg(
      func=pp.reset_arm_start, mode="reset",
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=("waist_yaw_joint", "waist_pitch_joint")
                                          + R.RIGHT_ARM_JOINTS),
              "down": ARM_DOWN, "p_down": 0.5, "ready_max": 0.1, "noise": 0.05}),
    "reset_hand": EventTermCfg(
      func=base_mdp.reset_joints_by_offset, mode="reset",
      params={"position_range": (-0.15, 0.15), "velocity_range": (0.0, 0.0), "asset_cfg": hand}),
    "reset_switch": EventTermCfg(func=mdp.reset_switch, mode="reset", params=dict(LAYOUT)),
    # --- physics ---
    "lever_friction": EventTermCfg(func=dr.joint_friction, mode="startup",
                                   params={"asset_cfg": SceneEntityCfg("switch", joint_names=("turn",)),
                                           "ranges": (0.04, 0.14), "operation": "abs"}),
    "hand_friction": EventTermCfg(func=dr.geom_friction, mode="startup",
                                  params={"asset_cfg": SceneEntityCfg("robot", geom_names=(r"right_hand_.*_collision\d*",)),
                                          "ranges": (0.4, 1.4), "operation": "abs", "axes": [0]}),
    "pd_gains": EventTermCfg(func=dr.pd_gains, mode="startup",
                             params={"asset_cfg": SceneEntityCfg("robot",
                                                                 joint_names=UPPER_BODY_OBS_JOINTS[:-len(R.RIGHT_HAND_JOINTS)]),
                                     "kp_range": (0.85, 1.15), "kd_range": (0.85, 1.15), "operation": "scale"}),
    "hand_gains": EventTermCfg(func=dr.pd_gains, mode="startup",
                               params={"asset_cfg": hand, "kp_range": (0.7, 1.3), "kd_range": (0.7, 1.3),
                                       "operation": "scale"}),
    "joint_friction": EventTermCfg(func=dr.joint_friction, mode="startup",
                                   params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_BODY_OBS_JOINTS),
                                           "ranges": (0.0, 0.05), "operation": "abs"}),
    "encoder_bias": EventTermCfg(func=dr.encoder_bias, mode="startup",
                                 params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_BODY_OBS_JOINTS),
                                         "bias_range": (-0.015, 0.015)}),
    "torso_com": EventTermCfg(func=dr.body_com_offset, mode="startup",
                              params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link", "pelvis")),
                                      "ranges": (-0.02, 0.02), "operation": "add"}),
    "torso_mass": EventTermCfg(func=dr.body_mass, mode="startup",
                               params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link", "pelvis")),
                                       "ranges": (0.9, 1.2), "operation": "scale"}),
    "leg_gains": EventTermCfg(func=dr.pd_gains, mode="startup",
                              params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r".*_hip_.*", r".*_knee_joint",
                                                                                         r".*_ankle_.*", "waist_roll_joint")),
                                      "kp_range": (0.6, 1.3), "kd_range": (0.6, 1.3), "operation": "scale"}),
    "foot_friction": EventTermCfg(func=dr.geom_friction, mode="startup",
                                  params={"asset_cfg": SceneEntityCfg("robot", geom_names=(r".*_foot\d_collision",)),
                                          "ranges": (0.4, 1.2), "operation": "abs", "axes": [0]}),
    # --- camera: the real one differs from the calibration the perception code assumes ---
    "cam_pos": EventTermCfg(func=dr.cam_pos, mode="startup",
                            params={"asset_cfg": SceneEntityCfg("robot", camera_names=("d435",)), "ranges": (-0.008, 0.008),
                                    "operation": "add"}),
    "cam_quat": EventTermCfg(func=dr.cam_quat, mode="startup",
                             params={"asset_cfg": SceneEntityCfg("robot", camera_names=("d435",)),
                                     "roll_range": (-0.02, 0.02), "pitch_range": (-0.02, 0.02), "yaw_range": (-0.02, 0.02)}),
    "cam_fovy": EventTermCfg(func=dr.cam_fovy, mode="startup",
                             params={"asset_cfg": SceneEntityCfg("robot", camera_names=("d435",)),
                                     "ranges": (CAM_FOVY - 1.0, CAM_FOVY + 1.0), "operation": "abs"}),
    # --- appearance ---
    "color_plate": EventTermCfg(func=pp.geom_color_hsv, mode="reset",
                                params={"asset_cfg": SceneEntityCfg("switch", geom_names=("plate_vis",)),
                                        "hue": (42.0, 55.0), "sat": (0.75, 1.0), "val": (0.6, 0.95)}),
    "color_lever": EventTermCfg(func=pp.geom_color_hsv, mode="reset",
                                params={"asset_cfg": SceneEntityCfg("switch", geom_names=("lever_vis",)),
                                        "hue": (0.0, 360.0), "sat": (0.0, 0.15), "val": (0.02, 0.16)}),
    "color_panel": EventTermCfg(func=pp.geom_color_hsv, mode="reset",
                                params={"asset_cfg": SceneEntityCfg("switch", geom_names=("panel_vis",)),
                                        "hue": (0.0, 360.0), "sat": (0.0, 0.18), "val": (0.3, 0.9)}),
    "color_robot": EventTermCfg(func=pp.geom_color_hsv, mode="reset",
                                params={"asset_cfg": SceneEntityCfg("robot", geom_names=(r".*_collision\d*",)),
                                        "hue": (0.0, 360.0), "sat": (0.0, 0.08), "val": (0.1, 0.85), "per_geom": True}),
    "lighting": EventTermCfg(func=pp.lighting, mode="reset", params={}),
    "push": EventTermCfg(func=base_mdp.push_by_setting_velocity, mode="interval", interval_range_s=(3.0, 6.0),
                         params={"velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-0.2, 0.2),
                                                    "roll": (-0.3, 0.3), "pitch": (-0.3, 0.3)}}),
  }

  rewards = {
    "reach": RewardTermCfg(func=mdp.reach, weight=1.5, params={"std": 0.35}),  # the hand starts ~45 cm away
    "reach_fine": RewardTermCfg(func=mdp.reach, weight=1.0, params={"std": 0.05}),
    "turn": RewardTermCfg(func=mdp.turn, weight=4.0),
    "at_goal": RewardTermCfg(func=mdp.at_goal, weight=4.0),
    "success": RewardTermCfg(func=mdp.success, weight=8.0),
    "action_rate": RewardTermCfg(func=base_mdp.action_rate_l2, weight=-0.02),
    "joint_vel": RewardTermCfg(func=pp.joint_vel_l2_subset, weight=-5e-3, params={"asset_cfg": policy_joints}),
    "joint_speed_excess": RewardTermCfg(func=pp.joint_speed_excess, weight=-1.0,
                                        params={"asset_cfg": policy_joints, "max_vel": dict(ARM_MAX_VEL), "factor": 1.2}),
    "joint_limits": RewardTermCfg(func=base_mdp.joint_pos_limits, weight=-5.0, params={"asset_cfg": policy_joints}),
    "pelvis_tilt": RewardTermCfg(func=pp.pelvis_tilt_l2, weight=-30.0),
    "panel_force": RewardTermCfg(func=mdp.panel_force, weight=-0.5),
    "arm_body": RewardTermCfg(func=pp.arm_table_force, weight=-1.0, params={"sensor_name": "arm_body", "threshold": 2.0}),
    "torque_sat": RewardTermCfg(func=pp.torque_saturation, weight=-20.0, params={"asset_cfg": policy_joints, "frac": 0.7}),
    "terminated": RewardTermCfg(func=base_mdp.is_terminated, weight=-50.0),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
    "robot_fell": TerminationTermCfg(func=pp.robot_fell),
    "nan": TerminationTermCfg(func=base_mdp.nan_detection),
  }

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(terrain=TerrainEntityCfg(terrain_type="plane"), num_envs=num_envs, env_spacing=2.5,
                   entities={"robot": robot_cfg(), "switch": switch_cfg()},
                   sensors=(head_cam, arm_panel, arm_body)),
    observations=observations,
    actions=actions,
    commands={},
    events=events,
    rewards=rewards,
    terminations=terminations,
    metrics={  # value at the last step of the episode: is it turned, and turned with the hand away
      "turned_at_end": MetricsTermCfg(func=mdp.at_goal, reduce="last"),
      "success_at_end": MetricsTermCfg(func=mdp.success, reduce="last"),
    },
    viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot", body_name="torso_link",
                        distance=1.3, elevation=-15.0, azimuth=140.0),
    sim=SimulationCfg(nconmax=96, njmax=500,
                      mujoco=MujocoCfg(timestep=0.002, iterations=10, ls_iterations=20, impratio=1.0, cone="pyramidal")),
    decimation=10,
    episode_length_s=8.0,
  )
  if play:
    cfg.events.pop("push", None)
  return cfg
