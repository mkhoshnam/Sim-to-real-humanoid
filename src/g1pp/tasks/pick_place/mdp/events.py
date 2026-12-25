"""Episode reset: table pose (height / distance), random cube and plate placement on the table."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.lab_api.math import quat_from_euler_xyz

from .scene import PLATE_HALF, TABLE_HALF

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _per_env_geom_half(env: "ManagerBasedRlEnv", geom_name: str, axis: int, env_ids: torch.Tensor) -> torch.Tensor:
  gid = env.sim.mj_model.geom(geom_name).id
  gs = env.sim.model.geom_size
  if gs.ndim == 3:
    return gs[env_ids, gid, axis]
  return gs[gid, axis].expand(len(env_ids))


def _uniform(lo: float, hi: float, n: int, device) -> torch.Tensor:
  return lo + (hi - lo) * torch.rand(n, device=device)


def reset_layout(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor | None,
  table_front_x: tuple[float, float] = (0.17, 0.21),
  table_height: tuple[float, float] = (0.72, 0.78),
  table_yaw: tuple[float, float] = (-0.05, 0.05),
  cube_x: tuple[float, float] = (0.27, 0.40),
  cube_y: tuple[float, float] = (-0.30, 0.02),
  plate_x: tuple[float, float] = (0.30, 0.40),
  plate_y: tuple[float, float] = (-0.30, 0.02),
  min_separation: float = 0.15,
) -> None:
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.long()
  n = len(env_ids)
  dev = env.device
  origin = env.scene.env_origins[env_ids]

  # Table (mocap): top surface at height h, front edge at x_front.
  h = _uniform(*table_height, n, dev)
  x_front = _uniform(*table_front_x, n, dev)
  tyaw = _uniform(*table_yaw, n, dev)
  tpos = torch.stack([x_front + TABLE_HALF[0], torch.zeros_like(h), h - TABLE_HALF[2]], -1) + origin
  zeros = torch.zeros_like(tyaw)
  tquat = quat_from_euler_xyz(zeros, zeros, tyaw)
  env.scene["table"].write_mocap_pose_to_sim(torch.cat([tpos, tquat], -1), env_ids=env_ids)

  # Cube / plate xy with rejection sampling for a minimum separation (vectorised, 16 tries).
  k = 16
  cx = _uniform(*cube_x, n * k, dev).view(n, k)
  cy = _uniform(*cube_y, n * k, dev).view(n, k)
  px = _uniform(*plate_x, n * k, dev).view(n, k)
  py = _uniform(*plate_y, n * k, dev).view(n, k)
  ok = torch.hypot(cx - px, cy - py) >= min_separation
  first = torch.where(ok.any(1), ok.float().argmax(1), torch.zeros(n, dtype=torch.long, device=dev))
  ar = torch.arange(n, device=dev)
  cx, cy, px, py = cx[ar, first], cy[ar, first], px[ar, first], py[ar, first]
  # fallback for the (rare) case with no valid candidate: put them at opposite ends of the y range
  bad = ~ok.any(1)
  cy = torch.where(bad, torch.full_like(cy, cube_y[0]), cy)
  py = torch.where(bad, torch.full_like(py, plate_y[1]), py)

  cyaw = _uniform(-math.pi, math.pi, n, dev)
  st0 = task_state(env)
  lying = st0["shape_cyl"][env_ids] & (torch.rand(n, device=dev) < st0["p_lying"][env_ids])  # v17: cylinder on its side
  st0["lying"][env_ids] = lying
  croll = torch.where(lying, torch.full_like(cyaw, math.pi / 2), zeros)
  cquat = quat_from_euler_xyz(croll, zeros, cyaw)
  from .common import object_support_half  # noqa: PLC0415 (circular import at module level)

  cube_half = object_support_half(env, cquat, env_ids)
  cpos = torch.stack([cx, cy, h + cube_half + 0.002], -1) + origin
  vel = torch.zeros(n, 6, device=dev)
  env.scene["cube"].write_root_state_to_sim(torch.cat([cpos, cquat, vel], -1), env_ids=env_ids)

  pyaw = _uniform(-0.4, 0.4, n, dev)
  pquat = quat_from_euler_xyz(zeros, zeros, pyaw)
  ppos = torch.stack([px, py, h + PLATE_HALF[2] + 0.002], -1) + origin
  env.scene["plate"].write_root_state_to_sim(torch.cat([ppos, pquat, vel], -1), env_ids=env_ids)

  # Remember spawn state for rewards (training-time only, never observed by the policy).
  st = task_state(env)
  st["table_h"][env_ids] = h
  st["plate_spawn_w"][env_ids] = ppos
  st["carried"][env_ids] = False


@requires_model_fields("geom_size", "geom_rbound", "geom_aabb")
def object_shapes(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, cube_cfg, plate_cfg, p_cylinder: float = 0.35,
                  box_half: tuple[float, float] = (0.02, 0.035), max_aspect: float = 1.6,
                  cyl_radius: tuple[float, float] = (0.02, 0.033), cyl_half_height: tuple[float, float] = (0.02, 0.04),
                  p_lying: float = 0.2, plate_scale: tuple[float, float] = (0.75, 1.25)) -> None:
  """v17 startup event (world, sim only): per env the object is a block (4-7 cm sides, aspect <= max_aspect) or a
  cylinder (radius 2-3.3 cm, height 4-8 cm; lying on its side in ``p_lying`` of the episodes), and the plate is
  12-20 cm. The inactive shape is shrunk to TINY inside the active one. Broadphase bounds are recomputed."""
  from mjlab.envs.mdp.dr.geom import _recompute_geom_bounds  # noqa: PLC0415

  from .scene import TINY  # noqa: PLC0415

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.long()
  n, dev = len(env_ids), env.device
  mj, gs = env.sim.mj_model, env.sim.model.geom_size
  g_box, g_cyl, g_plate = (mj.geom(k).id for k in ("cube/cube_geom", "cube/cyl_geom", "plate/plate_geom"))
  cyl = torch.rand(n, device=dev) < p_cylinder
  hb = box_half[0] + (box_half[1] - box_half[0]) * torch.rand(n, 3, device=dev)
  hb = torch.maximum(hb, hb.amax(-1, keepdim=True) / max_aspect)  # no slabs / sticks
  tiny3 = torch.full((n, 3), TINY, device=dev)
  r = _uniform(*cyl_radius, n, dev)
  hh = _uniform(*cyl_half_height, n, dev)
  cs = torch.stack([r, hh, torch.zeros_like(r)], -1)
  gs[env_ids, g_box] = torch.where(cyl[:, None], tiny3, hb).to(gs.dtype)
  gs[env_ids, g_cyl] = torch.where(cyl[:, None], cs, torch.tensor([TINY, TINY, 0.0], device=dev)).to(gs.dtype)
  sc = _uniform(*plate_scale, n, dev)
  ps = torch.tensor(PLATE_HALF, device=dev).expand(n, 3).clone()
  ps[:, :2] *= sc[:, None]
  gs[env_ids, g_plate] = ps.to(gs.dtype)
  _recompute_geom_bounds(env, env_ids.int(), cube_cfg)
  _recompute_geom_bounds(env, env_ids.int(), plate_cfg)
  st = task_state(env)
  st["shape_cyl"][env_ids] = cyl
  st["p_lying"][env_ids] = p_lying
  st["shapes_on"] = True


def require_orientation(env: "ManagerBasedRlEnv", env_ids, max_tilt: float = 0.35) -> None:
  """V20 (training rewards only): `on_plate` / `success` need the object within `max_tilt` rad of the way it spawned
  (upright, or lying for cylinders that spawn lying). See `common.quantities`."""
  task_state(env)["keep_orient"] = max_tilt


def task_state(env: "ManagerBasedRlEnv") -> dict[str, torch.Tensor]:
  """Small per-env buffers shared by events/rewards (lazily created on the env)."""
  st = getattr(env, "_g1pp_state", None)
  if st is None:
    st = {
      "table_h": torch.full((env.num_envs,), 0.75, device=env.device),
      "plate_spawn_w": torch.zeros(env.num_envs, 3, device=env.device),
      "success_steps": torch.zeros(env.num_envs, device=env.device),
      # latched: cube was grasped and lifted >= 3 cm at some point this episode (blocks push-onto-plate)
      "carried": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
      # v17 object variety (set by `object_shapes` at startup): cylinder instead of block; P(cylinder spawns lying)
      "shape_cyl": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
      "p_lying": torch.zeros(env.num_envs, device=env.device),
      "lying": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),  # this episode's cylinder lies down
    }
    env._g1pp_state = st
  return st


def reset_arm_start(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor | None,
  asset_cfg,
  down: dict[str, float],
  p_down: float = 0.4,
  noise: float = 0.05,
  mode: str = "mix",
  a_fixed: float | None = None,
  ready_max: float = 0.1,
) -> None:
  """Realistic start pose for the policy joints (waist + right arm), at rest.

  On the real robot the policy starts wherever the arm is when it is switched on: usually hanging at the side
  (Unitree's stand), or near the ready pose (after a previous task). Each episode: with probability p_down the arm
  starts in the `down` pose, otherwise at a blend in [0, ready_max] from the ready pose (keyframe) toward `down`;
  then a uniform ±noise offset per joint, clamped to the soft limits. Velocities are zero. Joints not in `down` blend
  toward their keyframe value (i.e. only get the noise). mode "ready" / "down" forces one end (evaluation).
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.long()
  n = len(env_ids)
  robot = env.scene[asset_cfg.name]
  jids = torch.as_tensor(asset_cfg.joint_ids, device=env.device, dtype=torch.long)
  names = [robot.joint_names[int(j)] for j in jids]
  ready = robot.data.default_joint_pos[env_ids][:, jids].clone()
  d = ready.clone()
  for k, nm in enumerate(names):
    if nm in down:
      d[:, k] = down[nm]
  if a_fixed is not None:  # diagnostics: one blend value for all envs
    a = torch.full((n, 1), float(a_fixed), device=env.device)
  elif mode == "mix":
    # only resting poses a real robot can be in: arm hanging, or near the ready pose. Mid blends (0.2-0.8) put the
    # hand inside the table edge (scripts/dev/check_start_pose.py), which is physically impossible.
    a = torch.where(torch.rand(n, 1, device=env.device) < p_down, torch.ones(n, 1, device=env.device),
                    ready_max * torch.rand(n, 1, device=env.device))
  else:
    a = torch.full((n, 1), 1.0 if mode == "down" else 0.0, device=env.device)
  q = ready + a * (d - ready) + _uniform(-noise, noise, n * len(names), env.device).view(n, -1)
  lim = robot.data.soft_joint_pos_limits[env_ids][:, jids]
  q = torch.max(torch.min(q, lim[..., 1]), lim[..., 0])
  robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids, joint_ids=jids)


def _hsv_to_rgb(h: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  """h degrees, s, v in [0,1] -> rgb [...,3] in [0,1]."""
  h = (h % 360.0) / 60.0
  c = v * s
  x = c * (1 - ((h % 2) - 1).abs())
  z = torch.zeros_like(h)
  i = h.floor().long() % 6
  r = torch.stack([c, x, z, z, x, c], -1).gather(-1, i[..., None]).squeeze(-1)
  g = torch.stack([x, c, c, x, z, z], -1).gather(-1, i[..., None]).squeeze(-1)
  b = torch.stack([z, z, x, c, c, x], -1).gather(-1, i[..., None]).squeeze(-1)
  return torch.stack([r, g, b], -1) + (v - c)[..., None]


def _geom_color_hsv_impl(env, env_ids, asset_cfg, hue, sat, val, per_geom: bool = False):
  from mjlab.envs.mdp.dr._core import _get_entity_indices

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.long()
  asset = env.scene[asset_cfg.name]
  gids = torch.as_tensor(_get_entity_indices(asset.indexing, asset_cfg, "geom", False), device=env.device).long()
  n, k = len(env_ids), (len(gids) if per_geom else 1)
  u = lambda r: r[0] + (r[1] - r[0]) * torch.rand(n, k, device=env.device)  # noqa: E731
  rgb = _hsv_to_rgb(u(hue), u(sat), u(val)).expand(n, len(gids), 3)
  rgba = env.sim.model.geom_rgba
  e, g = torch.meshgrid(env_ids, gids, indexing="ij")
  rgba[e, g, :3] = rgb.to(rgba.dtype)
  rgba[e, g, 3] = 1.0  # opaque (the robot's collision primitives are semi-transparent in the MJCF)




@requires_model_fields("geom_rgba")
def geom_color_hsv(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, asset_cfg, hue: tuple[float, float],
                   sat: tuple[float, float], val: tuple[float, float], per_geom: bool = False) -> None:
  """Colour randomisation in HSV (sim only: makes the robot's colour thresholds face real-world variation).

  Samples one colour per env (or per geom) uniformly in the given hue (degrees), saturation and value ranges.
  """
  _geom_color_hsv_impl(env, env_ids, asset_cfg, hue, sat, val, per_geom)


@requires_model_fields("light_dir", "light_diffuse", "light_specular")
def lighting(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, sun_light: int = 0, other_lights: tuple = (1,),
             tilt_max: float = 0.9, sun_intensity: tuple[float, float] = (0.2, 1.0),
             other_intensity: tuple[float, float] = (0.0, 0.7), warm_cool: float = 0.12,
             specular: tuple[float, float] = (0.0, 0.6)) -> None:
  """Lighting randomisation (sim only, every episode): the colour thresholds must work under real room light.

  * key light ("sun", casts shadows): direction tilted up to ``tilt_max`` rad from vertical, any azimuth, so shadows
    and shading fall from every side; intensity in ``sun_intensity``;
  * other lights: intensity in ``other_intensity`` (0 = off);
  * colour temperature: one warm/cool tint per env (R x (1 + t), B x (1 - t), |t| <= ``warm_cool``) for all lights;
  * specular strength in ``specular`` (highlights / glare on the cube, plate and table).
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.long()
  n, dev = len(env_ids), env.device
  u = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(n, *s, device=dev)  # noqa: E731
  m = env.sim.model
  th, ph = u(0.0, tilt_max), u(0.0, 2 * math.pi)
  d = torch.stack([torch.sin(th) * torch.cos(ph), torch.sin(th) * torch.sin(ph), -torch.cos(th)], -1)
  m.light_dir[env_ids, sun_light] = d.to(m.light_dir.dtype)
  t = u(-warm_cool, warm_cool)
  tint = torch.stack([1 + t, 1 + u(-0.03, 0.03), 1 - t], -1)
  for li, rng in [(sun_light, sun_intensity)] + [(i, other_intensity) for i in other_lights]:
    m.light_diffuse[env_ids, li] = (u(*rng)[:, None] * tint).to(m.light_diffuse.dtype)
    m.light_specular[env_ids, li] = u(*specular)[:, None].expand(n, 3).to(m.light_specular.dtype)


@requires_model_fields("geom_solref")
def contact_softness(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, asset_cfgs: tuple, timeconst=(0.004, 0.03)):
  """Contact stiffness DR (sim only): solref time constant per env for the given geoms (soft ... stiff contact), so the
  grasp does not rely on one engine's contact model (MuJoCo and Isaac disagree right after finger contact)."""
  from mjlab.envs.mdp.dr._core import _get_entity_indices

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.long()
  tc = timeconst[0] + (timeconst[1] - timeconst[0]) * torch.rand(len(env_ids), 1, device=env.device)
  sr = env.sim.model.geom_solref
  for ac in asset_cfgs:
    asset = env.scene[ac.name]
    gids = torch.as_tensor(_get_entity_indices(asset.indexing, ac, "geom", False), device=env.device).long()
    e, g = torch.meshgrid(env_ids, gids, indexing="ij")
    sr[e, g, 0] = tc.expand(-1, len(gids)).to(sr.dtype)
