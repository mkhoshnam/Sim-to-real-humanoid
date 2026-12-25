"""Task quantities from simulator state, shared by rewards / terminations / metrics (training only).

Computed once per env step and cached. NEVER used by actor observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.sensor import ContactSensor

from .events import task_state
from .scene import PLATE_HALF

# v12: success needs the cube centre within 4 cm of the plate centre: the whole cube is then on the 16 cm plate even
# rotated 45 deg (8 - 2.75*sqrt(2) = 4.1 cm). Before, up to 6.5 cm counted, and in Isaac a cube left near the edge
# tipped half off the plate.
PLACE_TOL = 0.04

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def object_support_half(env: "ManagerBasedRlEnv", quat_w: torch.Tensor, env_ids=None) -> torch.Tensor:
  """Half height of the object along world z for orientation ``quat_w`` (distance from its centre to the surface it
  rests on): block sum_i |a_i| h_i, cylinder |a_z| hh + sqrt(1 - a_z^2) r, with a = world z in the body frame. The
  object is a block and a cylinder in one body (one of them TINY), so the larger of the two is the real one."""
  from mjlab.utils.lab_api.math import quat_apply_inverse  # noqa: PLC0415

  mj, gs = env.sim.mj_model, env.sim.model.geom_size
  ids = slice(None) if env_ids is None else env_ids
  n = quat_w.shape[0]
  a = quat_apply_inverse(quat_w, torch.tensor([0.0, 0.0, 1.0], device=quat_w.device).expand(n, 3)).abs()
  if gs.ndim == 3:
    hb, hc = gs[ids, mj.geom("cube/cube_geom").id], gs[ids, mj.geom("cube/cyl_geom").id]
  else:
    hb, hc = gs[mj.geom("cube/cube_geom").id].expand(n, 3), gs[mj.geom("cube/cyl_geom").id].expand(n, 3)
  box = (a * hb).sum(-1)
  cyl = a[:, 2] * hc[:, 1] + torch.sqrt((1.0 - a[:, 2].square()).clamp(min=0.0)) * hc[:, 0]
  return torch.maximum(box, cyl)


def plate_half(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """[N, 3] per-env plate half sizes (v17 randomises the plate size)."""
  gs = env.sim.model.geom_size
  gid = env.sim.mj_model.geom("plate/plate_geom").id
  return gs[:, gid] if gs.ndim == 3 else gs[gid].expand(env.num_envs, 3)


@dataclass
class TaskQuantities:
  grasp_w: torch.Tensor
  cube_w: torch.Tensor
  cube_vel_w: torch.Tensor
  plate_w: torch.Tensor
  cube_half: torch.Tensor
  rest_z: torch.Tensor  # cube centre height when resting on the table (current orientation)
  place_z: torch.Tensor  # cube centre height when resting on the plate
  d_grasp_cube: torch.Tensor
  d_cube_plate_xy: torch.Tensor
  lift: torch.Tensor  # cube height above its resting height
  contact_thumb: torch.Tensor
  contact_fingers: torch.Tensor
  contact_palm: torch.Tensor
  grasped: torch.Tensor
  on_plate: torch.Tensor
  released: torch.Tensor
  success: torch.Tensor
  plate_shift: torch.Tensor
  place_tol: torch.Tensor  # success radius (4 cm on the 16 cm plate, smaller on small plates)


def _site_idx(env, name: str) -> int:
  cache = getattr(env, "_g1pp_site_cache", None)
  if cache is None:
    cache = env._g1pp_site_cache = {}
  if name not in cache:
    cache[name] = env.scene["robot"].find_sites((name,))[0][0]
  return cache[name]


def quantities(env: "ManagerBasedRlEnv") -> TaskQuantities:
  key = env.common_step_counter
  cached = getattr(env, "_g1pp_q", None)
  if cached is not None and cached[0] == key:
    return cached[1]
  robot, cube, plate = env.scene["robot"], env.scene["cube"], env.scene["plate"]
  st = task_state(env)
  grasp_w = robot.data.site_pos_w[:, _site_idx(env, "right_grasp")]
  cube_w = cube.data.root_link_pos_w
  plate_w = plate.data.root_link_pos_w
  if st["shape_cyl"].any() or st.get("shapes_on", False):  # v17 world: any block / cylinder, any orientation
    cube_half = object_support_half(env, cube.data.root_link_quat_w)
  else:  # v13-v15 definition (cube half height, orientation ignored): keeps the frozen results reproducible
    gid = env.sim.mj_model.geom("cube/cube_geom").id
    gs = env.sim.model.geom_size
    cube_half = gs[:, gid, 2] if gs.ndim == 3 else gs[gid, 2].expand(env.num_envs)
  ph = plate_half(env)
  table_top = st["table_h"] + env.scene.env_origins[:, 2]
  rest_z = table_top + cube_half
  place_z = plate_w[:, 2] + ph[:, 2] + cube_half
  # success tolerance: 4 cm on the 16 cm plate (v12); smaller plates need the object closer to the centre
  place_tol = (ph[:, :2].amin(-1) - 0.04).clamp(0.02, PLACE_TOL)
  d_grasp_cube = torch.norm(grasp_w - cube_w, dim=-1)
  d_xy = torch.norm(cube_w[:, :2] - plate_w[:, :2], dim=-1)
  lift = cube_w[:, 2] - rest_z
  th: ContactSensor = env.scene["thumb_cube"]
  fi: ContactSensor = env.scene["fingers_cube"]
  pa: ContactSensor = env.scene["palm_cube"]
  c_th = (th.data.found > 0).any(-1)
  c_fi = (fi.data.found > 0).any(-1)
  c_pa = (pa.data.found > 0).any(-1)
  # pinch (thumb vs fingers) or power grasp (fingers wrap the cube against the palm)
  grasped = c_fi & (c_th | c_pa)
  vel = cube.data.root_link_lin_vel_w
  st["carried"] |= grasped & (lift > 0.03)
  # only counts if the cube got there by being carried (pushing/sliding it onto the plate pays nothing)
  on_plate = (d_xy < ph[:, :2].amin(-1) - 0.015) & ((cube_w[:, 2] - place_z).abs() < 0.012) & st["carried"]
  keep = st.get("keep_orient")  # V20 (opt-in, reward only): placed only if it stands the way it was found
  if keep is not None:
    qw = cube.data.root_link_quat_w
    tilt = torch.acos((1.0 - 2.0 * (qw[:, 1].square() + qw[:, 2].square())).clamp(-1.0, 1.0))
    on_plate &= (tilt - st["lying"].float() * (torch.pi / 2)).abs() < keep
  released = ~(c_th | c_fi | c_pa) & (d_grasp_cube > 0.05)
  success = on_plate & (d_xy < place_tol) & released & (torch.norm(vel, dim=-1) < 0.05)
  plate_shift = torch.norm(plate_w[:, :2] - st["plate_spawn_w"][:, :2], dim=-1)
  q = TaskQuantities(grasp_w, cube_w, vel, plate_w, cube_half, rest_z, place_z, d_grasp_cube, d_xy, lift,
                     c_th, c_fi, c_pa, grasped, on_plate, released, success, plate_shift, place_tol)
  env._g1pp_q = (key, q)
  return q
