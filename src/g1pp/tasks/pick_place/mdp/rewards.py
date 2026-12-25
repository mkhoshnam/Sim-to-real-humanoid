"""Staged dense reward for pick-and-place (training only; uses simulator state, as rewards must).

Stages: reach the cube -> close the hand on it -> lift -> carry above the plate -> lower onto
the plate -> open the hand and move away (success). Each stage only pays once the previous one is
(approximately) satisfied, so the policy cannot collect late-stage reward by e.g. pushing the plate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.sensor import ContactSensor

from .common import quantities
from .events import task_state

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def reach(env: "ManagerBasedRlEnv", std: float = 0.1) -> torch.Tensor:
  q = quantities(env)
  r = 1.0 - torch.tanh(q.d_grasp_cube / std)
  # once the (carried) cube sits on the plate, reaching is "done": full reward, held or not
  return torch.where(q.on_plate, torch.ones_like(r), r)


def reach_fine(env: "ManagerBasedRlEnv", std: float = 0.02) -> torch.Tensor:
  """v12: centred grasp. The right_grasp site sits midway between the index and middle fingers, opposite the thumb,
  at the depth where carried cubes sit; v11b held cubes 2.5 cm towards the middle finger (index finger on the
  edge). Also pays while carrying, so it rewards keeping the cube centred in the hand."""
  q = quantities(env)
  r = 1.0 - torch.tanh(q.d_grasp_cube / std)
  return torch.where(q.on_plate, torch.ones_like(r), r)


def grasp(env: "ManagerBasedRlEnv") -> torch.Tensor:
  q = quantities(env)
  # a placed cube counts as fully grasped, so opening the hand on the plate costs nothing
  return ((q.grasped & (q.d_grasp_cube < 0.06)) | q.on_plate).float()


def lift(env: "ManagerBasedRlEnv", height: float = 0.06) -> torch.Tensor:
  q = quantities(env)
  r = (q.lift / height).clamp(0.0, 1.0) * q.grasped.float()
  # a placed cube counts as fully lifted (otherwise lowering it onto the plate would be penalised)
  return torch.where(q.on_plate, torch.ones_like(r), r)


def _carried(q) -> torch.Tensor:
  return (q.grasped & (q.lift > 0.02)).float()


def transport(env: "ManagerBasedRlEnv", std: float = 0.15) -> torch.Tensor:
  q = quantities(env)
  return (1.0 - torch.tanh(q.d_cube_plate_xy / std)) * torch.maximum(_carried(q), q.on_plate.float())


def transport_fine(env: "ManagerBasedRlEnv", std: float = 0.03) -> torch.Tensor:
  q = quantities(env)
  return (1.0 - torch.tanh(q.d_cube_plate_xy / std)) * torch.maximum(_carried(q), q.on_plate.float())


def lower(env: "ManagerBasedRlEnv", std: float = 0.04) -> torch.Tensor:
  """Bring the cube down to the plate surface once it is above the plate."""
  q = quantities(env)
  above = (q.d_cube_plate_xy < 0.04).float()
  holding = torch.maximum((q.grasped & task_state(env)["carried"]).float(), q.on_plate.float())
  return above * holding * (1.0 - torch.tanh((q.cube_w[:, 2] - q.place_z).abs() / std))


def release(env: "ManagerBasedRlEnv", dist: float = 0.08) -> torch.Tensor:
  """Cube placed on the plate: reward letting go and moving the hand away (bridges to `success`)."""
  q = quantities(env)
  no_touch = ~(q.contact_thumb | q.contact_fingers | q.contact_palm)
  placed = q.on_plate & (q.d_cube_plate_xy < q.place_tol)  # v12: letting go near the plate edge pays nothing
  return placed.float() * (0.3 * no_touch.float() + 0.7 * (q.d_grasp_cube / dist).clamp(0.0, 1.0))


def success(env: "ManagerBasedRlEnv") -> torch.Tensor:
  return quantities(env).success.float()


def plate_shift_l1(env: "ManagerBasedRlEnv") -> torch.Tensor:
  return quantities(env).plate_shift


def arm_table_force(env: "ManagerBasedRlEnv", sensor_name: str, threshold: float = 15.0) -> torch.Tensor:
  s: ContactSensor = env.scene[sensor_name]
  f = torch.norm(s.data.force, dim=-1)  # [B, P]
  return (f - threshold).clamp(min=0.0).sum(-1) / 10.0


def joint_vel_l2_subset(env: "ManagerBasedRlEnv", asset_cfg) -> torch.Tensor:
  robot = env.scene[asset_cfg.name]
  return robot.data.joint_vel[:, asset_cfg.joint_ids].square().sum(-1)


_SPEED_LIMIT_CACHE: dict = {}


def joint_speed_excess(env: "ManagerBasedRlEnv", asset_cfg, max_vel: dict, factor: float = 1.2) -> torch.Tensor:
  """Sum over joints of relu(|qd| - factor * limit)^2: keeps the *physical* joint speed near the rate limiter's
  target-speed limit (PD catch-up overshoot otherwise runs ~1.5x faster). Reward only (true joint velocity)."""
  import re

  robot = env.scene[asset_cfg.name]
  ids = asset_cfg.joint_ids
  key = (id(env), str(ids))
  if key not in _SPEED_LIMIT_CACHE:
    names = [robot.joint_names[i] for i in (ids.tolist() if torch.is_tensor(ids) else list(ids))]
    lim = [next(v for pat, v in max_vel.items() if re.fullmatch(pat, n)) for n in names]
    _SPEED_LIMIT_CACHE[key] = torch.tensor(lim, device=env.device) * factor
  lim = _SPEED_LIMIT_CACHE[key]
  # excess capped at 1 rad/s per joint: brief contact spikes (wrist up to ~15 rad/s for a few ms) must not dominate
  return (robot.data.joint_vel[:, ids].abs() - lim).clamp(min=0.0, max=1.0).square().sum(-1)


_EFFORT_CACHE: dict = {}


def torque_saturation(env: "ManagerBasedRlEnv", asset_cfg, frac: float = 0.7) -> torch.Tensor:
  """Sum over joints of relu(|tau| / effort_limit - frac)^2 (actuator torque in joint space). Reward only."""
  robot = env.scene[asset_cfg.name]
  ids = asset_cfg.joint_ids
  key = (id(env), str(ids))
  if key not in _EFFORT_CACHE:
    m = env.sim.mj_model
    names = [robot.joint_names[i] for i in (ids.tolist() if torch.is_tensor(ids) else list(ids))]
    _EFFORT_CACHE[key] = torch.tensor([float(m.actuator_forcerange[m.actuator("robot/" + n).id][1]) for n in names],
                                      device=env.device)
  eff = _EFFORT_CACHE[key]
  return (robot.data.qfrc_actuator[:, ids].abs() / eff - frac).clamp(min=0.0).square().sum(-1)


def pelvis_tilt_l2(env: "ManagerBasedRlEnv") -> torch.Tensor:
  g = env.scene["robot"].data.projected_gravity_b
  return g[:, :2].square().sum(-1)


# --- v18 secure grasp (reward only, sim state; opt-in via make_env_cfg(secure_grasp=...)) -------------------------
# scripts/dev/check_grasp_fail.py (v15 / v17b): in "not lifted" episodes the fingers do close and pinch, but the hand
# closes ~1 cm further out on the object (fingertip grip, often tilted) and the pinch is lost within the first 2-3 cm
# of lift (97-100% vs ~50% in successes); the policy rarely retries.


def close_far(env: "ManagerBasedRlEnv", dist: float = 0.035, near: float = 0.10) -> torch.Tensor:
  """1 while the hand is commanded more than half closed with the object centre > dist from the grasp site (but
  within `near`), before the object is carried: close only when it is deep in the hand."""
  q = quantities(env)
  g = env.action_manager.get_term("grasp")._g[:, 0]
  closed = (g + 1.0) * 0.5 > 0.5
  return (closed & (q.d_grasp_cube > dist) & (q.d_grasp_cube < near) & ~task_state(env)["carried"]).float()


def grasp_slip(env: "ManagerBasedRlEnv", max_lift: float = 0.03) -> torch.Tensor:
  """1 on the step a pinch is lost while the object is still below `max_lift` and not yet carried (slipped out
  during the lift)."""
  q = quantities(env)
  prev = getattr(env, "_g1pp_prev_grasped", None)
  if prev is None:
    prev = env._g1pp_prev_grasped = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  fresh = env.episode_length_buf <= 1
  slip = prev & ~q.grasped & (q.lift < max_lift) & ~task_state(env)["carried"] & ~fresh
  prev.copy_(q.grasped & ~fresh)
  return slip.float()


# --- v19 topple (reward only, sim state; opt-in via make_env_cfg(topple=...)) -----------------------------------------
# Step 30 (NOTES step30-orient / step30-p1-dev): tall and round targets are toppled while the hand closes; at the first
# 5 deg of tilt the nearest finger link sits ~0.67 half-heights above the object centre in failures vs ~0.20 at closure
# in clean grasps. Both terms are rewards only (simulator state); the actor inputs are unchanged.


def _tilt(quat_w: torch.Tensor) -> torch.Tensor:
  """Angle (rad) between the object's own z axis and world z; quat (w, x, y, z)."""
  zz = 1.0 - 2.0 * (quat_w[:, 1].square() + quat_w[:, 2].square())
  return torch.acos(zz.clamp(-1.0, 1.0))


def _spawn_tilt(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Tilt of the object at the start of the episode (lying cylinders start at ~90 deg), refreshed on fresh episodes."""
  tilt = _tilt(env.scene["cube"].data.root_link_quat_w)
  st = getattr(env, "_g1pp_spawn_tilt", None)
  if st is None:
    st = env._g1pp_spawn_tilt = tilt.clone()
  fresh = env.episode_length_buf <= 1
  st[fresh] = tilt[fresh]
  return st


def topple(env: "ManagerBasedRlEnv", full: float = 0.785) -> torch.Tensor:
  """Before the object is carried: its tilt change from the spawn orientation, scaled to [0, 1] at `full` rad."""
  tilt = _tilt(env.scene["cube"].data.root_link_quat_w)
  d = (tilt - _spawn_tilt(env)).abs()
  return ((d / full).clamp(0.0, 1.0) * (~task_state(env)["carried"]).float())


def tilt_held(env: "ManagerBasedRlEnv", full: float = 0.785) -> torch.Tensor:
  """V20: the same tilt change as `topple`, while the object is held after it was first carried (not on the plate)."""
  q = quantities(env)
  d = (_tilt(env.scene["cube"].data.root_link_quat_w) - _spawn_tilt(env)).abs()
  held = task_state(env)["carried"] & q.grasped & ~q.on_plate
  return (d / full).clamp(0.0, 1.0) * held.float()


def contact_high(env: "ManagerBasedRlEnv", free: float = 0.3, upright: float = 0.3) -> torch.Tensor:
  """Before the object is carried, on objects standing at spawn (tilt < `upright` rad): while the index / middle
  fingers touch the object, how far the higher of their distal links sits above the object centre, in object
  half-heights beyond `free` (0 at or below `free`, capped at 1)."""
  q = quantities(env)
  robot = env.scene["robot"]
  ids = getattr(env, "_g1pp_tip_ids", None)
  if ids is None:
    ids = env._g1pp_tip_ids = robot.find_bodies(("right_hand_index_1_link", "right_hand_middle_1_link"))[0]
  z_tip = robot.data.body_link_pos_w[:, ids, 2].amax(-1)
  rel = (z_tip - q.cube_w[:, 2]) / q.cube_half.clamp_min(1e-3)
  standing = _spawn_tilt(env) < upright
  on = q.contact_fingers & standing & ~task_state(env)["carried"]
  return ((rel - free).clamp(0.0, 1.0) * on.float())
