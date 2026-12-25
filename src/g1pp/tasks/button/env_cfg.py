"""G1 + Dex3 presses a push button, learned end to end (PPO): the switch task's robot, camera errors and
randomisation, with a button world and its own camera reading (``g1pp.button_perception``).

Actor: encoders, IMU, own last action, the button as the head camera sees it (and whether its lamp is seen green).
Every episode: button position, height and panel direction, colours, light, camera errors, robot dynamics at random.
"""

from __future__ import annotations

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from g1pp.tasks.button import mdp
from g1pp.tasks.pick_place import mdp as pp
from g1pp.tasks.pick_place.env_cfg import CAMERA_EXTRA
from g1pp.tasks.switch.env_cfg import CAM_FOVY, make_env_cfg as make_switch_cfg

LAYOUT = dict(x=(0.28, 0.40), y=(-0.20, 0.05), z=(0.86, 1.02), yaw=(-0.25, 0.25), roll=(-0.05, 0.05),
              pitch=(-0.12, 0.12))


def make_env_cfg(play: bool = False, num_envs: int = 4096) -> ManagerBasedRlEnvCfg:
  cfg = make_switch_cfg(play=play, num_envs=num_envs)
  entities = dict(cfg.scene.entities)
  entities.pop("switch")
  entities["button"] = EntityCfg(spec_fn=mdp.button_spec)
  cfg.scene.entities = entities

  arm = ContactMatch(mode="subtree", pattern="right_shoulder_pitch_link", entity="robot")
  sensors = [s for s in cfg.scene.sensors if s.name != "arm_panel"]
  for name, body in (("arm_panel", "panel"), ("arm_cap", "cap")):
    sensors.append(ContactSensorCfg(name=name, primary=arm,
                                    secondary=ContactMatch(mode="body", pattern=body, entity="button"),
                                    fields=("found", "force"), reduce="netforce"))
  cfg.scene.sensors = tuple(sensors)

  actor = cfg.observations["actor"].terms
  actor.pop("command")
  actor.pop("switch")
  actor["button"] = ObservationTermCfg(func=mdp.button_estimate, params={
    "sensor_name": "head_cam", "nominal_fovy": CAM_FOVY, "frame_period": 2, "latency_steps": (1, 4),
    "camera_extra": CAMERA_EXTRA})
  cfg.observations["critic"].terms["priv"] = ObservationTermCfg(func=mdp.priv_button_state)

  cfg.actions.pop("detent")
  cfg.actions["lamp"] = mdp.ButtonLampActionCfg(entity_name="button")

  ev = cfg.events
  for name in ("reset_switch", "lever_friction", "color_plate", "color_lever"):
    ev.pop(name)
  ev["reset_button"] = EventTermCfg(func=mdp.reset_button, mode="reset", params=dict(LAYOUT))
  ev["color_cap"] = EventTermCfg(func=pp.geom_color_hsv, mode="reset",
                                 params={"asset_cfg": SceneEntityCfg("button", geom_names=("cap_vis",)),
                                         "hue": (-10.0, 10.0), "sat": (0.75, 1.0), "val": (0.5, 0.95)})
  ev["color_collar"] = EventTermCfg(func=pp.geom_color_hsv, mode="reset",
                                    params={"asset_cfg": SceneEntityCfg("button", geom_names=("collar_vis",)),
                                            "hue": (0.0, 360.0), "sat": (0.0, 0.1), "val": (0.15, 0.8)})
  ev["color_panel"] = EventTermCfg(func=pp.geom_color_hsv, mode="reset",
                                   params={"asset_cfg": SceneEntityCfg("button", geom_names=("panel_vis",)),
                                           "hue": (0.0, 360.0), "sat": (0.0, 0.18), "val": (0.3, 0.9)})

  old = cfg.rewards
  keep = ("action_rate", "joint_vel", "joint_speed_excess", "joint_limits", "pelvis_tilt", "arm_body", "torque_sat",
          "terminated")
  cfg.rewards = {
    "reach": RewardTermCfg(func=mdp.reach, weight=1.5, params={"std": 0.35}),
    "reach_fine": RewardTermCfg(func=mdp.reach, weight=1.0, params={"std": 0.05}),
    "push_depth": RewardTermCfg(func=mdp.push_depth, weight=4.0),
    "pressed": RewardTermCfg(func=mdp.pressed, weight=4.0),
    "success": RewardTermCfg(func=mdp.success, weight=8.0),
    "hit_force": RewardTermCfg(func=mdp.hit_force, weight=-0.5),
    **{k: old[k] for k in keep},
  }
  cfg.metrics = {
    "pressed_at_end": MetricsTermCfg(func=mdp.pressed, reduce="last"),
    "success_at_end": MetricsTermCfg(func=mdp.success, reduce="last"),
  }
  cfg.episode_length_s = 6.0
  return cfg

