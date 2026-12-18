"""Unitree G1 (29 DoF) + Dex3-1 hands as an mjlab entity.

Motor armature comes from mjlab's G1 model (Unitree rotor inertias and gear ratios). PD gains:
see the three groups below (balance-controller stand-in, arm_sdk-style upper body, Dex3 fingers).
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import torch

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1c
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

ROOT = Path(__file__).resolve().parents[2]
G1_DEX3_XML = ROOT / "assets" / "g1_dex3" / "g1_dex3.xml"


def get_spec() -> mujoco.MjSpec:
  assert G1_DEX3_XML.exists(), f"{G1_DEX3_XML} missing: run `uv run python -m g1pp.assets.build_g1_dex3`"
  return mujoco.MjSpec.from_file(str(G1_DEX3_XML))


# Command latency policy -> motor for the joints the policy drives: 1-10 physics steps (2-20 ms), random per env.
# (Unitree DDS lowcmd + motor driver; feedback is not delayed here, observation latency is modelled separately.)
CMD_DELAY_STEPS = (1, 10)


def _pd(names, kp, kd, effort, armature, delay: bool = False) -> BuiltinPositionActuatorCfg:
  lag = CMD_DELAY_STEPS if delay else (0, 0)
  return BuiltinPositionActuatorCfg(target_names_expr=names, stiffness=kp, damping=kd, effort_limit=effort,
                                    armature=armature, delay_min_lag=lag[0], delay_max_lag=lag[1])


# --- Lower body + waist roll: held by a stiff PD stand. On the real robot this role is played by
#     Unitree's built-in balance controller (arm_sdk mode), which the policy never commands. ---
_LEGS = (
  _pd((r".*_hip_pitch_joint", r".*_hip_yaw_joint"), 400.0, 10.0, 88.0, g1c.ACTUATOR_7520_14.reflected_inertia),
  _pd((r".*_hip_roll_joint", r".*_knee_joint"), 600.0, 24.0, 139.0, g1c.ACTUATOR_7520_22.reflected_inertia),
  # ankle stiffness must exceed m*g*h (~250 Nm/rad over both ankles) or the robot topples forward
  # (scripts/dev/stand_grid.py); 700/25 stands with ~2 deg static lean and survives 0.1 m/s pushes.
  _pd((r".*_ankle_pitch_joint", r".*_ankle_roll_joint"), 700.0, 25.0, 50.0, 2 * g1c.ACTUATOR_5020.reflected_inertia),
  _pd(("waist_roll_joint",), 200.0, 5.0, 50.0, 2 * g1c.ACTUATOR_5020.reflected_inertia),
)
# --- Joints the policy commands (waist yaw/pitch + arms): arm_sdk-style PD gains, identical in sim
#     and on the robot (Unitree's g1 arm_sdk example uses kp=60, kd=1.5 for arms). Armature from
#     Unitree rotor inertias / gear ratios (mjlab). ---
_UPPER = (
  _pd(("waist_yaw_joint",), 200.0, 5.0, 88.0, g1c.ACTUATOR_7520_14.reflected_inertia, delay=True),
  _pd(("waist_pitch_joint",), 200.0, 5.0, 50.0, 2 * g1c.ACTUATOR_5020.reflected_inertia, delay=True),
  _pd((r".*_shoulder_pitch_joint", r".*_shoulder_roll_joint", r".*_shoulder_yaw_joint", r".*_elbow_joint"),
      60.0, 1.5, 25.0, g1c.ACTUATOR_5020.reflected_inertia, delay=True),
  _pd((r".*_wrist_roll_joint",), 40.0, 1.0, 25.0, g1c.ACTUATOR_5020.reflected_inertia, delay=True),
  _pd((r".*_wrist_pitch_joint", r".*_wrist_yaw_joint"), 20.0, 0.5, 5.0, g1c.ACTUATOR_4010.reflected_inertia, delay=True),
)
# --- Dex3-1 fingers. Effort limits from the Menagerie description (thumb_0 2.45 Nm, rest 1.4 Nm);
#     kp/kd in the range of the Unitree Dex3 SDK examples. ---
_DEX3 = (
  _pd((r".*_hand_(thumb_[12]|index_[01]|middle_[01])_joint",), 2.0, 0.1, 1.4, 0.003, delay=True),
  _pd((r".*_hand_thumb_0_joint",), 2.0, 0.1, 2.45, 0.003, delay=True),
)

G1_DEX3_ARTICULATION = EntityArticulationInfoCfg(actuators=_LEGS + _UPPER + _DEX3, soft_joint_pos_limit_factor=0.9)

# Standing pose: right hand hovering above the near edge of the table (forearm horizontal; G1
# elbow=0 is a 90 deg bend), left arm hanging at the side. Legs: mjlab's knees-bent keyframe.
STAND_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.76),
  joint_pos={
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    "left_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.25,
    "left_elbow_joint": 1.2,
    "right_shoulder_pitch_joint": -0.1,
    "right_shoulder_roll_joint": -0.5,
    "right_elbow_joint": 0.0,
  },
  joint_vel={".*": 0.0},
)

# Collisions. Hand geoms need real friction (condim 3) to grasp; feet condim 3 as in mjlab; other
# robot geoms keep mjlab's frictionless (condim 1) contacts.
# Contact filtering (bitmasks) keeps only the contacts that matter, which is ~2x cheaper than full
# self-collision on 4096 worlds:
#   world (ground, table, cube, plate): contype 1, conaffinity 1 (MuJoCo default)
#   right arm + hand: contype 2, conaffinity 1|4 -> hits the world and the robot's own body
#   rest of the body (legs, torso, head, left arm): contype 4, conaffinity 1 -> hits the world only
_HAND = r"^(left|right)_hand_.*_collision\d*$"
_FOOT = r"^(left|right)_foot[1-7]_collision$"
_RIGHT_ARM = r"^right_(shoulder_yaw|elbow_yaw|wrist|hand_.*)_collision\d*$"
G1_DEX3_COLLISION = CollisionCfg(
  geom_names_expr=(r".*_collision\d*",),
  contype={_RIGHT_ARM: 2, r".*": 4},
  conaffinity={_RIGHT_ARM: 5, r".*": 1},
  condim={_FOOT: 3, _HAND: 3, r".*": 1},
  priority={_FOOT: 1, _HAND: 1, r".*": 0},
  friction={_FOOT: (0.6,), _HAND: (1.0,)},
)


def get_g1_dex3_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=STAND_KEYFRAME,
    collisions=(G1_DEX3_COLLISION,),
    spec_fn=get_spec,
    articulation=G1_DEX3_ARTICULATION,
  )


##
# Joint groups used by the task.
##

RIGHT_ARM_JOINTS = (
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)
POLICY_ARM_JOINTS = ("waist_yaw_joint",) + RIGHT_ARM_JOINTS

RIGHT_HAND_JOINTS = tuple(
  f"right_hand_{n}_joint"
  for n in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
)
# Open -> closed synergy for the right Dex3 hand (scripts/dev/hand_synergy.py): open is the
# Dex3 zero pose (~19 cm thumb/finger aperture), closed is a thumb-to-fingertip pinch (aperture
# ~0), so a 5 cm cube is contacted around 70% closure and squeezed by the remaining PD error.
RIGHT_HAND_OPEN = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
RIGHT_HAND_CLOSED = (0.0, -0.14, -1.06, 1.0, 1.0, 1.0, 1.0)

# Absolute joint-target action scale (rad per unit action) around the ready pose.
ARM_ACTION_SCALE = {
  "waist_yaw_joint": 0.4,
  "waist_pitch_joint": 0.15,
  r"right_(shoulder|elbow).*": 0.6,
  r"right_wrist_.*": 0.8,
}


def synergy_targets(g: torch.Tensor, open_q: torch.Tensor, closed_q: torch.Tensor) -> torch.Tensor:
  """Map a grasp command g in [-1, 1] (-1 open, +1 closed) to the 7 finger joint targets."""
  s = (g.clamp(-1.0, 1.0) + 1.0) * 0.5
  return open_q + s * (closed_q - open_q)
