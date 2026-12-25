"""Walk to the panel (learned steering over the frozen learned walking policy).

Actor: the switch as the head camera sees it (held with its age), IMU, waist angles, own last commands, the walking
clock. No odometry and no simulator pose: what it cannot see it has to remember (GRU actor). It controls forward,
sideways and turn speed and the waist (to look up when far, down when close).
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import CameraSensorCfg, ContactMatch, ContactSensorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from g1pp.tasks.approach import mdp
from g1pp.tasks.pick_place import mdp as pp
from g1pp.tasks.pick_place.env_cfg import CAMERA_EXTRA
from g1pp.tasks.switch import mdp as sw
from g1pp.tasks.switch.env_cfg import CAM_FOVY, switch_cfg
from g1pp.tasks.walk.env_cfg import WAIST_JOINTS, UpperBodyActionCfg, make_walk_cfg

CAM_W, CAM_H = 256, 144  # the 9 cm plate is about 7 pixels wide at 2.5 m
LAYOUT = dict(distance=(0.7, 2.2), bearing=(-0.9, 0.9), facing=(-0.6, 0.6), height=(0.86, 1.02))


def make_env_cfg(play: bool = False, num_envs: int = 2048) -> ManagerBasedRlEnvCfg:
  cfg = make_walk_cfg(play=False)
  cfg.scene.num_envs = num_envs
  cfg.scene.entities = {**cfg.scene.entities, "switch": switch_cfg()}

  head_cam = CameraSensorCfg(name="head_cam", camera_name="robot/d435", width=CAM_W, height=CAM_H,
                             data_types=("rgb", "depth"), enabled_geom_groups=(0, 3), use_textures=False,
                             use_shadows=True)
  touch = ContactSensorCfg(name="robot_panel",
                           primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
                           secondary=ContactMatch(mode="body", pattern="panel", entity="switch"),
                           fields=("found", "force"), reduce="netforce")
  cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != "self_collision") + (head_cam, touch)

  # the walking policy's inputs, the same terms in the same order as in its own task
  old = cfg.observations["actor"]
  walk_terms = dict(old.terms)
  walk_terms["waist_cmd"] = ObservationTermCfg(func=mdp.walk_waist_cmd)
  walk_terms["clock"] = ObservationTermCfg(func=mdp.walk_clock)
  walk_terms["actions"] = ObservationTermCfg(func=mdp.walk_last_action)
  walk_terms["command"] = ObservationTermCfg(func=mdp.walk_command)
  walk_group = ObservationGroupCfg(walk_terms, enable_corruption=not play, history_length=old.history_length)

  waist = SceneEntityCfg("robot", joint_names=WAIST_JOINTS)
  actor_terms = {
    "imu": ObservationTermCfg(func=pp.imu, params={"add_noise": True}),  # before "switch": gives it the up direction
    "waist": ObservationTermCfg(func=base_mdp.joint_pos_rel, params={"asset_cfg": waist, "biased": True},
                                noise=Unoise(n_min=-0.01, n_max=0.01)),
    "last": ObservationTermCfg(func=mdp.steer_last),
    "clock": ObservationTermCfg(func=mdp.walk_clock),
    "switch": ObservationTermCfg(func=sw.switch_estimate, params={
      "sensor_name": "head_cam", "nominal_fovy": CAM_FOVY, "frame_period": 3, "latency_steps": (2, 6),
      "camera_extra": CAMERA_EXTRA, "min_plate": 8, "max_depth": 3.5, "open_px": 0, "render_on_capture": True}),
  }
  cfg.observations = {
    "walk": walk_group,
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=not play),
    "critic": ObservationGroupCfg({"priv": ObservationTermCfg(func=mdp.priv_approach_state)}, enable_corruption=False),
  }

  cfg.actions = {"steer": mdp.SteerActionCfg(entity_name="robot", legs=cfg.actions["joint_pos"],
                                             upper=UpperBodyActionCfg(entity_name="robot"))}
  cfg.commands = {}
  cfg.curriculum = {}

  keep = {k: cfg.events[k] for k in ("reset_robot_joints", "push_robot", "foot_friction", "encoder_bias", "base_com")}
  cfg.events = {
    "reset_base": EventTermCfg(func=base_mdp.reset_root_state_uniform, mode="reset",
                               params={"pose_range": {"yaw": (-0.15, 0.15)}, "velocity_range": {}}),
    **keep,
    "reset_approach": EventTermCfg(func=mdp.reset_approach, mode="reset", params=dict(LAYOUT)),
    "cam_pos": EventTermCfg(func=base_mdp.dr.cam_pos, mode="startup",
                            params={"asset_cfg": SceneEntityCfg("robot", camera_names=("d435",)),
                                    "ranges": (-0.008, 0.008), "operation": "add"}),
    "cam_quat": EventTermCfg(func=base_mdp.dr.cam_quat, mode="startup",
                             params={"asset_cfg": SceneEntityCfg("robot", camera_names=("d435",)),
                                     "roll_range": (-0.02, 0.02), "pitch_range": (-0.02, 0.02),
                                     "yaw_range": (-0.02, 0.02)}),
    "color_plate": EventTermCfg(func=pp.geom_color_hsv, mode="reset",
                                params={"asset_cfg": SceneEntityCfg("switch", geom_names=("plate_vis",)),
                                        "hue": (42.0, 55.0), "sat": (0.75, 1.0), "val": (0.6, 0.95)}),
    "color_panel": EventTermCfg(func=pp.geom_color_hsv, mode="reset",
                                params={"asset_cfg": SceneEntityCfg("switch", geom_names=("panel_vis",)),
                                        "hue": (0.0, 360.0), "sat": (0.0, 0.18), "val": (0.3, 0.9)}),
    "lighting": EventTermCfg(func=pp.lighting, mode="reset", params={}),
  }

  cfg.rewards = {
    "closer": RewardTermCfg(func=mdp.closer, weight=2.0, params={"std": 0.8}),
    "closer_fine": RewardTermCfg(func=mdp.closer, weight=2.0, params={"std": 0.12}),
    "facing": RewardTermCfg(func=mdp.facing, weight=1.0),
    "arrived": RewardTermCfg(func=mdp.arrived, weight=6.0),
    "look_at": RewardTermCfg(func=mdp.look_at, weight=1.0),  # turn towards the panel (to find it, to keep it)
    "settle": RewardTermCfg(func=mdp.settle, weight=2.0),  # at the spot, ask the legs for nothing
    "action_rate": RewardTermCfg(func=base_mdp.action_rate_l2, weight=-0.05),
    "panel_touch": RewardTermCfg(func=mdp.panel_touch, weight=-10.0),
    "pelvis_tilt": RewardTermCfg(func=pp.pelvis_tilt_l2, weight=-5.0),
    "terminated": RewardTermCfg(func=base_mdp.is_terminated, weight=-50.0),
  }
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
    "robot_fell": TerminationTermCfg(func=pp.robot_fell),
    "nan": TerminationTermCfg(func=base_mdp.nan_detection),
  }
  cfg.metrics = {"arrived_at_end": MetricsTermCfg(func=mdp.arrived, reduce="last")}
  cfg.episode_length_s = 14.0
  if play:
    cfg.events.pop("push_robot")
  return cfg
