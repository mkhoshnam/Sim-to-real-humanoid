"""v13 moving cube: the world model of a person / stick pushing the cube (pure torch, shared MuJoCo / Isaac).

This is part of the simulated *world*, like domain randomisation: it may use simulator state (cube pose, hand pose,
contacts). The robot never sees any of it except through its camera (the cube moving, and the pusher in the image).

* Motion: a force-limited horizontal push toward a target (velocity controller + friction feed-forward, <= force_max)
  with an anti-tip torque (as if pushed low on the face). The push ends at the target, after a timeout, or as soon as
  the robot touches the cube (a person lets go). Nothing moves a grasped or carried cube.
* Pusher appearance: a capsule (forearm / stick) behind the cube along the push direction, tilted up; posed here,
  rendered by the simulator without collision.
* Stages (curriculum), relative to the hand's approach direction (cube - hand):
    1: short push (3-6 cm) roughly along the approach direction
    2: short push (3-8 cm) in any direction
    3: longer push (6-15 cm) sideways or back towards/past the hand (not forward)
    4: anywhere else in the reachable layout (>= 12 cm, not within 60 deg of the approach direction), faster and
       started earlier, up to 2 moves per episode
"""

from __future__ import annotations

import math

import torch

MAX_LEVEL = 4
# stage -> (angle range around the approach direction [rad] or None = anywhere in the layout, distance [m], speed [m/s])
STAGES = {
  1: ((-0.45, 0.45), (0.03, 0.06), (0.05, 0.15)),
  2: ((-math.pi, math.pi), (0.03, 0.08), (0.05, 0.20)),
  3: ((math.pi / 3, 2 * math.pi - math.pi / 3), (0.06, 0.15), (0.08, 0.25)),
  4: (None, (0.12, 0.35), (0.20, 0.40)),
}
# hand-cube distance that starts a push, per stage (later stages start earlier so the cube really gets away)
TRIGGER = {0: (0.05, 0.25), 1: (0.05, 0.25), 2: (0.05, 0.25), 3: (0.08, 0.30), 4: (0.10, 0.40)}


def quat_from_euler_xyz(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
  """(w, x, y, z) of Rz(yaw) Ry(pitch) Rx(roll)."""
  cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
  cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
  cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
  return torch.stack([cy * cr * cp + sy * sr * sp, cy * sr * cp - sy * cr * sp,
                      cy * cr * sp + sy * sr * cp, sy * cr * cp - cy * sr * sp], -1)


def _seg_dist(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  ab = b - a
  t = ((p - a) * ab).sum(-1) / ab.square().sum(-1).clamp(min=1e-9)
  return torch.norm(a + t.clamp(0, 1)[..., None] * ab - p, dim=-1)


class PushWorld:
  """Per-env push state machine. Call ``reset(ids, level)`` at episode start and ``step(...)`` every control step."""

  def __init__(self, num_envs: int, device, dt: float, layout: dict, p_static: float = 0.3, fixed_stage: bool = False,
               plate_clear: float = 0.13, force_max: float = 5.0, kv: float = 30.0, mu_ff: float = 1.0,
               timeout: float = 3.0, pusher_len: float = 0.09, pusher_radius: float = 0.022, pusher_elev: float = 0.6,
               withdraw_s: float = 0.0, withdraw_speed: float = 0.3):
    self.n, self.dev, self.dt = num_envs, device, dt
    self.layout = layout
    self.p_static, self.fixed_stage = p_static, fixed_stage
    self.plate_clear, self.force_max, self.kv, self.mu_ff, self.timeout = plate_clear, force_max, kv, mu_ff, timeout
    self.pusher_len, self.pusher_radius, self.pusher_elev = pusher_len, pusher_radius, pusher_elev
    # v16: after a push the person's hand / stick withdraws along its own axis for withdraw_s seconds (0 = vanishes at
    # once, as in v13-v15) instead of disappearing; ``visible`` = pushing or withdrawing
    self.withdraw_s, self.withdraw_speed = withdraw_s, withdraw_speed
    z = lambda *s, **k: torch.zeros(num_envs, *s, device=device, **k)  # noqa: E731
    self.stage = z(dtype=torch.long)
    self.moves_left = z(dtype=torch.long)
    self.active = z(dtype=torch.bool)
    self.target = z(2)
    self.speed = z()
    self.t_active = z()
    self.trig_dist = z()
    self.trig_time = z()
    self.cooldown = z()
    self.t_ep = z()
    self.n_moves = z()
    self.dirn = z(2)
    self.wd_t = z()
    self.last_tip, self.last_axis, self.last_quat = z(3), z(3), z(4)
    self.visible = z(dtype=torch.bool)
    self.seg_a = self.seg_b = None
    self._st_lo = torch.tensor([0.0] + [STAGES[s][2][0] for s in (1, 2, 3, 4)], device=device)
    self._st_hi = torch.tensor([0.0] + [STAGES[s][2][1] for s in (1, 2, 3, 4)], device=device)
    self._tr_lo = torch.tensor([TRIGGER[s][0] for s in range(5)], device=device)
    self._tr_hi = torch.tensor([TRIGGER[s][1] for s in range(5)], device=device)

  def reset(self, ids: torch.Tensor, level: int):
    n = len(ids)
    lvl = max(level, 1)
    stage = (torch.full((n,), lvl, device=self.dev) if self.fixed_stage
             else torch.randint(1, lvl + 1, (n,), device=self.dev))
    stage = torch.where(torch.rand(n, device=self.dev) < self.p_static, torch.zeros_like(stage), stage)
    if level == 0:
      stage.zero_()
    self.stage[ids] = stage
    two = (stage == 4) & (torch.rand(n, device=self.dev) < 0.5)
    self.moves_left[ids] = (stage > 0).long() + two.long()
    self.active[ids] = False
    self.visible[ids] = False
    for buf in (self.t_active, self.t_ep, self.cooldown, self.n_moves, self.wd_t):
      buf[ids] = 0.0
    self._sample_trigger(ids, first=True)

  def _sample_trigger(self, ids: torch.Tensor, first: bool):
    n = len(ids)
    st = self.stage[ids]
    lo, hi = self._tr_lo[st], self._tr_hi[st]
    self.trig_dist[ids] = lo + (hi - lo) * torch.rand(n, device=self.dev)
    self.trig_time[ids] = self.t_ep[ids] + (0.3 if first else 0.5) + 4.0 * torch.rand(n, device=self.dev)

  def _plan(self, ids, c_xy, g_xy, p_xy, o_xy):
    """Targets for new pushes: returns (has_target, target_xy, speed)."""
    k, n, dev = 16, len(ids), self.dev
    stage = self.stage[ids]
    app = c_xy - g_xy
    app = app / torch.norm(app, dim=-1, keepdim=True).clamp(min=1e-6)
    base = torch.atan2(app[:, 1], app[:, 0])[:, None]
    cand = torch.zeros(n, k, 2, device=dev)
    L = self.layout
    for s in (1, 2, 3, 4):
      m = stage == s
      if not m.any():
        continue
      ang_r, d_r, _ = STAGES[s]
      mi = m.nonzero().squeeze(-1)
      if ang_r is None:
        x = L["cube_x"][0] + (L["cube_x"][1] - L["cube_x"][0]) * torch.rand(len(mi), k, device=dev)
        y = L["cube_y"][0] + (L["cube_y"][1] - L["cube_y"][0]) * torch.rand(len(mi), k, device=dev)
        cand[mi] = torch.stack([x, y], -1) + o_xy[mi, None]
      else:
        a = base[mi] + ang_r[0] + (ang_r[1] - ang_r[0]) * torch.rand(len(mi), k, device=dev)
        d = d_r[0] + (d_r[1] - d_r[0]) * torch.rand(len(mi), k, device=dev)
        cand[mi] = c_xy[mi, None] + d[..., None] * torch.stack([torch.cos(a), torch.sin(a)], -1)
    rel = cand - o_xy[:, None]
    inside = ((rel[..., 0] >= L["cube_x"][0] - 0.02) & (rel[..., 0] <= L["cube_x"][1] + 0.02)
              & (rel[..., 1] >= L["cube_y"][0] - 0.02) & (rel[..., 1] <= L["cube_y"][1] + 0.02))
    clear = _seg_dist(p_xy[:, None], c_xy[:, None].expand_as(cand), cand) > self.plate_clear
    dc = cand - c_xy[:, None]
    dn = torch.norm(dc, dim=-1)
    cos_app = (dc * app[:, None]).sum(-1) / dn.clamp(min=1e-6)
    s4 = (stage == 4)[:, None]
    far = (dn > 0.025) & (~s4 | ((dn > STAGES[4][1][0]) & (cos_app < 0.5)))
    ok = inside & clear & far
    has = ok.any(1)
    tgt = cand[torch.arange(n, device=dev), ok.float().argmax(1)]
    lo, hi = self._st_lo[stage], self._st_hi[stage]
    return has, tgt, lo + (hi - lo) * torch.rand(n, device=dev)

  def step(self, cube_w, cube_vel_w, cube_half, cube_mass, grasp_w, plate_w, origin, touched, hands_off):
    """All world-frame tensors. touched: robot in contact with the cube; hands_off: not touched, never carried, cube
    resting on the table. Returns (force [N,3], torque [N,3], pusher_pos [N,3] or None if idle, pusher_quat)."""
    dt, dev, N = self.dt, self.dev, self.n
    self.t_ep += dt
    self.t_active = torch.where(self.active, self.t_active + dt, torch.zeros_like(self.t_active))
    c_xy = cube_w[:, :2]
    dist = torch.norm(self.target - c_xy, dim=-1)
    done = self.active & ((dist < 0.008) | ~hands_off | (self.t_active > self.timeout))
    if done.any():
      self.wd_t = torch.where(done, torch.full_like(self.wd_t, self.withdraw_s), self.wd_t)
      self.active &= ~done
      self.cooldown = torch.where(done, 0.3 + 0.7 * torch.rand(N, device=dev), self.cooldown)
      self._sample_trigger(done.nonzero().squeeze(-1), first=False)
    self.cooldown = (self.cooldown - dt).clamp(min=0.0)
    d_gc = torch.norm(grasp_w - cube_w, dim=-1)
    want = (~self.active & (self.moves_left > 0) & hands_off & (self.cooldown <= 0.0)
            & ((d_gc < self.trig_dist) | (self.t_ep > self.trig_time)))
    if want.any():
      ids = want.nonzero().squeeze(-1)
      has, tgt, spd = self._plan(ids, c_xy[ids], grasp_w[ids, :2], plate_w[ids, :2], origin[ids, :2])
      self.moves_left[ids] -= 1  # used up even without a valid target (the cube then just stays)
      go = ids[has]
      self.target[go] = tgt[has]
      self.speed[go] = spd[has]
      self.active[go] = True
      self.t_active[go] = 0.0
      self.n_moves[go] += 1
      if (~has).any():
        self._sample_trigger(ids[~has], first=False)
    act = self.active
    rem = self.target - c_xy
    dist = torch.norm(rem, dim=-1, keepdim=True)
    dirn = rem / dist.clamp(min=1e-6)
    self.dirn = torch.where(act[:, None], dirn, self.dirn)
    v_des = dirn * torch.minimum(self.speed[:, None], 2.5 * dist)
    f = cube_mass[:, None] * (self.kv * (v_des - cube_vel_w[:, :2]) + self.mu_ff * 9.81 * dirn * (dist > 0.008).float())
    f = f * (self.force_max / torch.norm(f, dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
    f = f * act[:, None].float()
    zero = torch.zeros(N, 1, device=dev)
    force = torch.cat([f, zero], -1)
    h = 0.7 * cube_half[:, None]
    torque = torch.cat([h * f[:, 1:2], -h * f[:, 0:1], zero], -1)
    # pusher pose: fingertip just behind the cube, capsule axis back along -dirn and up by pusher_elev
    d = self.dirn
    ce, se = math.cos(self.pusher_elev), math.sin(self.pusher_elev)
    axis = torch.cat([-d * ce, torch.full((N, 1), se, device=dev)], -1)
    tip = torch.cat([c_xy - d * (cube_half[:, None] + self.pusher_radius + 0.004),
                     (cube_w[:, 2] - 0.3 * cube_half)[:, None]], -1)
    # withdrawing (not pushing): back along the last axis from the last pose
    wd = ~act & (self.wd_t > 0.0)
    back = self.last_axis * (self.withdraw_speed * (self.withdraw_s - self.wd_t))[:, None]
    tip = torch.where(wd[:, None], self.last_tip + back, tip)
    axis = torch.where(wd[:, None], self.last_axis, axis)
    pos = tip + axis * self.pusher_len
    self.seg_a, self.seg_b = tip, tip + 2.0 * self.pusher_len * axis  # capsule axis (nominal size), for clearance
    yaw = torch.atan2(-d[:, 1], -d[:, 0])
    quat = quat_from_euler_xyz(torch.zeros_like(yaw), torch.full_like(yaw, math.pi / 2 - self.pusher_elev), yaw)
    quat = torch.where(wd[:, None], self.last_quat, quat)
    self.last_tip = torch.where(act[:, None], tip, self.last_tip)
    self.last_axis = torch.where(act[:, None], axis, self.last_axis)
    self.last_quat = torch.where(act[:, None], quat, self.last_quat)
    self.visible = act | wd
    self.wd_t = torch.where(act, torch.zeros_like(self.wd_t), (self.wd_t - dt).clamp(min=0.0))
    return force, torque, pos, quat

  def critic_obs(self, cube_w: torch.Tensor) -> torch.Tensor:
    a = self.active.float()[:, None]
    return torch.cat([a, (self.target - cube_w[:, :2]) * a, self.speed[:, None] * a, self.moves_left.float()[:, None]], -1)
