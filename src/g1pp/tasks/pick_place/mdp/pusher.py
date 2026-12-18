"""v13: the cube is moved while the robot reaches for it (the world, not the robot: sim state allowed here).

MuJoCo wrapper around ``g1pp.pusher_core.PushWorld`` (the same world model runs in the Isaac evaluator). The push is
an external force on the cube (xfrc_applied); the pusher is a visual-only mocap capsule seen by the head camera.

Curriculum (global level L, adaptive): each episode is static with p_static, otherwise a stage in 1..L (see
pusher_core). L goes up when the success rate of episodes at stage L reaches ``ratio`` x the static success rate.
"""

from __future__ import annotations

import math

from typing import TYPE_CHECKING

import torch

from mjlab.managers.event_manager import requires_model_fields

from g1pp.pusher_core import MAX_LEVEL, PushWorld

from .common import quantities
from .events import _geom_color_hsv_impl, task_state

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

PARK = (0.0, 0.0, -3.0)  # pusher parked under the floor (invisible) when idle
__all__ = ["MAX_LEVEL", "push_state", "push_curriculum", "reset_pusher", "cube_pusher", "pusher_color", "priv_push_state"]


def push_state(env: "ManagerBasedRlEnv", **world_kw) -> dict:
  ps = getattr(env, "_g1pp_push", None)
  if ps is None:
    n, dev = env.num_envs, env.device
    ps = {
      "level": 0,
      "world": None,
      "succ": torch.zeros(n, dtype=torch.bool, device=dev),
      "pusher_kind": torch.zeros(n, device=dev),  # 1 = hand (skin), 0 = stick
      "win": torch.zeros(4, device=dev),  # curriculum window: [n_static, s_static, n_top, s_top]
      # v17 recovery: a slip knocks the carried object out of the hand once per armed episode (world only)
      "slip_armed": torch.zeros(n, dtype=torch.bool, device=dev),
      "slipped": torch.zeros(n, dtype=torch.bool, device=dev),
      "slip_t": torch.zeros(n, dtype=torch.long, device=dev),
      "slip_f": torch.zeros(n, 3, device=dev),
    }
    env._g1pp_push = ps
  if ps["world"] is None and world_kw:
    ps["world"] = PushWorld(env.num_envs, env.device, env.step_dt, **world_kw)
  return ps


def push_curriculum(env: "ManagerBasedRlEnv", env_ids, p_static: float = 0.3, ratio: float = 0.85,
                    min_episodes: int = 1500, start_level: int = 1, max_level: int = MAX_LEVEL):
  """Curriculum term (runs before the reset events): bookkeeping of the finishing episodes, level update."""
  ps = push_state(env)
  if ps.get("started") is None:
    ps["level"], ps["started"] = start_level, True
  w = ps["world"]
  if isinstance(env_ids, slice):
    env_ids = torch.arange(env.num_envs, device=env.device)
  if w is not None and env.common_step_counter > 0 and len(env_ids) > 0:
    st, sc = w.stage[env_ids], ps["succ"][env_ids].float()
    static, top = st == 0, st == ps["level"]
    ps["win"] += torch.stack([static.sum(), (sc * static).sum(), top.sum(), (sc * top).sum()]).float()
    win = ps["win"]
    if win[2] >= min_episodes and win[0] >= min_episodes * p_static:
      r_static, r_top = win[1] / win[0], win[3] / win[2]
      ps["last_rates"] = (float(r_static), float(r_top))
      if r_top >= ratio * r_static and ps["level"] < max_level:
        ps["level"] += 1
      ps["win"].zero_()
  r = ps.get("last_rates", (0.0, 0.0))
  return {"level": float(ps["level"]), "success_static": r[0], "success_top_stage": r[1]}


def reset_pusher(env: "ManagerBasedRlEnv", env_ids, layout: dict, p_static: float = 0.3, fixed_stage: bool = False,
                 withdraw_s: float = 0.0, slip_p: float = 0.0):
  """Reset event: sample this episode's stage and first trigger, clear the force, park the pusher.
  slip_p: probability that this episode has a mid-carry slip (v17 recovery training; 0 = off)."""
  ps = push_state(env, layout=layout, p_static=p_static, fixed_stage=fixed_stage, withdraw_s=withdraw_s)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.long()
  n, dev = len(env_ids), env.device
  ps["world"].reset(env_ids, ps["level"])
  ps["succ"][env_ids] = False
  ps["slip_armed"][env_ids] = torch.rand(n, device=dev) < slip_p
  ps["slipped"][env_ids] = False
  ps["slip_t"][env_ids] = 0
  env.scene["cube"].write_external_wrench_to_sim(torch.zeros(n, 1, 3, device=dev), torch.zeros(n, 1, 3, device=dev),
                                                 env_ids=env_ids)
  _park(env, env_ids)


def _park(env, env_ids):
  n = len(env_ids)
  pos = torch.tensor(PARK, device=env.device).expand(n, 3) + env.scene.env_origins[env_ids]
  quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device).expand(n, 4)
  env.scene["pusher"].write_mocap_pose_to_sim(torch.cat([pos, quat], -1), env_ids=env_ids)


def cube_pusher(env: "ManagerBasedRlEnv", env_ids, slip_accel: tuple[float, float] = (30.0, 80.0), slip_force_max: float = 20.0,
                slip_steps: int = 8,
                slip_hazard: float = 0.1, slip_min_dist: float = 0.08, slip_min_lift: float = 0.02):
  """Step event (every control step, after rewards): run the push world, apply the wrench, pose the pusher.
  v17 slip (armed episodes only): while the object is carried >= slip_min_lift high and >= slip_min_dist from the
  plate, with hazard slip_hazard per step, a force pulse (random sideways + down, mass x slip_accel, at most
  slip_force_max N, up to slip_steps steps) knocks it out of the hand; the pulse stops once the object is free (a
  fixed 8-20 N pulse flung 30 g objects at tens of m/s and blew up the physics: NaN at v17 it5136). The policy has
  to notice (camera) and pick it up again."""
  ps = push_state(env)
  w: PushWorld = ps["world"]
  q = quantities(env)
  st = task_state(env)
  cube = env.scene["cube"]
  ps["succ"] |= q.success
  touched = q.contact_thumb | q.contact_fingers | q.contact_palm
  hands_off = ~touched & ~st["carried"] & (q.lift < 0.01)
  bm = env.sim.model.body_mass
  gb = int(cube.indexing.body_ids[0])
  mass = bm[:, gb] if bm.ndim == 2 else bm[gb].expand(env.num_envs)
  force, torque, pos, quat = w.step(q.cube_w, q.cube_vel_w, q.cube_half, mass, q.grasp_w, q.plate_w,
                                    env.scene.env_origins, touched, hands_off)
  if ps["slip_armed"].any() or (ps["slip_t"] > 0).any():
    dev = env.device
    go = (ps["slip_armed"] & st["carried"] & q.grasped & (q.lift > slip_min_lift) & (q.d_cube_plate_xy > slip_min_dist)
          & (torch.rand(env.num_envs, device=dev) < slip_hazard))
    if go.any():
      k = int(go.sum())
      ang = 2 * math.pi * torch.rand(k, device=dev)
      d = torch.stack([torch.cos(ang), torch.sin(ang), -0.5 - 1.0 * torch.rand(k, device=dev)], -1)
      d = d / d.norm(dim=-1, keepdim=True)
      acc = slip_accel[0] + (slip_accel[1] - slip_accel[0]) * torch.rand(k, 1, device=dev)
      mag = (acc * mass[go][:, None]).clamp(max=slip_force_max)
      ps["slip_f"][go] = d * mag
      ps["slip_t"][go] = slip_steps
      ps["slip_armed"][go] = False
      ps["slipped"][go] = True
    on = ps["slip_t"] > 0
    force = force + ps["slip_f"] * on[:, None].float()
    # free of the hand (after the first step): stop pushing, gravity does the rest
    free = on & ~go & ~touched
    ps["slip_t"] = torch.where(free, torch.zeros_like(ps["slip_t"]), (ps["slip_t"] - 1).clamp(min=0))
  force, torque = torch.nan_to_num(force), torch.nan_to_num(torque)  # never write a non-finite wrench
  cube.write_external_wrench_to_sim(force[:, None], torque[:, None])
  act = w.visible  # pushing or withdrawing
  if act.any():
    ids = act.nonzero().squeeze(-1)
    env.scene["pusher"].write_mocap_pose_to_sim(torch.cat([pos[ids], quat[ids]], -1), env_ids=ids)
  idle = (~act).nonzero().squeeze(-1)
  if len(idle):
    _park(env, idle)


@requires_model_fields("geom_rgba")
def pusher_color(env: "ManagerBasedRlEnv", env_ids, asset_cfg, p_hand: float = 0.5):
  """Reset event: the pusher looks like a hand / sleeve (skin tones, can fall inside the cube's red window) or a
  stick / pen (neutral colours)."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.long()
  hand = torch.rand(len(env_ids), device=env.device) < p_hand
  push_state(env)["pusher_kind"][env_ids] = hand.float()
  ih, istk = env_ids[hand], env_ids[~hand]
  if len(ih):
    _geom_color_hsv_impl(env, ih, asset_cfg, (5.0, 35.0), (0.2, 0.6), (0.35, 0.95))
  if len(istk):
    _geom_color_hsv_impl(env, istk, asset_cfg, (0.0, 360.0), (0.0, 0.15), (0.1, 0.9))


def priv_push_state(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Critic only: [push active, target - cube (world xy), commanded speed, moves left]."""
  w = push_state(env)["world"]
  if w is None:  # observation shapes may be probed before the first reset
    return torch.zeros(env.num_envs, 5, device=env.device)
  # nan_to_num: the task quantities are cached per step before resets; after a rare physics blow-up (reset by the
  # `nan` termination) the cached cube position of that env is NaN while this observation is computed post-reset
  # (crashed v17 it5136 and v18 ~it5430: output/dev/nan_debug). Identical whenever the values are finite.
  return torch.nan_to_num(w.critic_obs(quantities(env).cube_w), nan=0.0, posinf=0.0, neginf=0.0)
