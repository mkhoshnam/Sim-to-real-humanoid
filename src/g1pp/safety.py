"""Runtime safety layer for the deployed arm policy (robot side; also run in sim by scripts/dev/check_safety.py).

It sits between the policy's rate-limited arm targets and the motor commands. It only reads what the robot has:

  q, dq      measured joint position / velocity of the commanded joints (encoders)
  tau        measured joint torque (``motor_state.tau_est`` on the G1; ``actuator_force`` in sim)
  q_cmd      the arm target the controller is about to send (after the rate limiter)
  grav_b     gravity direction in the pelvis/IMU frame (from the IMU quaternion or the gravity filter)
  frame_age  seconds since the newest camera frame was captured
  estop      operator e-stop button

Checks (one bit each in ``SafetyStatus.flags``):

  LIMIT      q_cmd outside the soft joint limits                -> clamped (no fault)
  WORKSPACE  q_cmd puts the grasp site / wrist outside the box  -> keep the last safe target (no fault)
  SPEED      |dq| above the per-joint limit for n_speed steps   -> fault
  TORQUE     |tau| above the per-joint limit for n_torque steps -> fault (arm pressing on something)
  TRACK      |q_cmd - q| above the per-joint limit for n_track  -> fault (arm blocked)
  TILT       body tilt above max_tilt                           -> fault
  CAMERA     frame_age above max_frame_age                      -> hold (no latch; resumes on fresh frames)
  ESTOP      operator e-stop                                    -> fault

A fault latches: the arm target freezes at the measured position at the time of the fault (no jump), the hand keeps
its last command (a held cube is not dropped) and only ``clear()`` releases it. ``mode="observe"`` computes
everything but passes the policy command through unchanged (used to measure false trips).

The forward kinematics is a plain torch chain read once from the MJCF (``Chain.from_mjcf``); it needs no simulator at
run time (``Chain.save`` / ``Chain.load`` give a JSON copy for the robot PC).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import torch

LIMIT, WORKSPACE, SPEED, TORQUE, TRACK, TILT, CAMERA, ESTOP = (1 << i for i in range(8))
FLAG_NAMES = {LIMIT: "limit", WORKSPACE: "workspace", SPEED: "speed", TORQUE: "torque", TRACK: "track",
              TILT: "tilt", CAMERA: "camera", ESTOP: "estop"}
LATCHING = SPEED | TORQUE | TRACK | TILT | ESTOP


def flag_names(bits: int) -> list[str]:
  return [n for b, n in FLAG_NAMES.items() if bits & b]


# --------------------------------------------------------------------------------------------------------------------
# Forward kinematics
# --------------------------------------------------------------------------------------------------------------------


def _qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  aw, ax, ay, az = a.unbind(-1)
  bw, bx, by, bz = b.unbind(-1)
  return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                      aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _qrot(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  w, xyz = q[..., :1], q[..., 1:]
  t = 2.0 * torch.cross(xyz, v, dim=-1)
  return v + w * t + torch.cross(xyz, t, dim=-1)


@dataclass
class Chain:
  """Serial chain of hinge joints from the pelvis to a site: per link (body pos, body quat, joint axis, joint name)."""

  pos: list[list[float]]
  quat: list[list[float]]
  axis: list[list[float]]
  joints: list[str]
  site_pos: list[float]
  # extra points (e.g. the wrist) given as (link index, offset in that link's frame)
  points: dict[str, tuple[int, list[float]]] = field(default_factory=dict)
  bodies: list[str] = field(default_factory=list)  # body name of each link (the torso frame is "torso_link")

  @staticmethod
  def from_mjcf(path: str, site: str = "right_grasp", points: dict[str, str] | None = None) -> "Chain":
    """Read the chain pelvis -> site from an MJCF. ``points`` maps a name to a body whose origin is also tracked."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(path)
    s = m.site(site)
    b = int(s.bodyid[0])
    bodies = []
    while m.body_parentid[b] != 0:  # stop below the free-floating pelvis
      bodies.append(b)
      b = int(m.body_parentid[b])
    bodies.reverse()
    pos, quat, axis, joints = [], [], [], []
    for b in bodies:
      assert m.body_jntnum[b] <= 1, m.body(b).name
      pos.append(m.body_pos[b].tolist())
      quat.append(m.body_quat[b].tolist())
      if m.body_jntnum[b] == 1:
        j = int(m.body_jntadr[b])
        assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and not m.jnt_pos[j].any()
        axis.append(m.jnt_axis[j].tolist())
        joints.append(m.joint(j).name)
      else:
        axis.append([0.0, 0.0, 0.0])
        joints.append("")
    pts = {}
    for name, body in (points or {}).items():
      bid = m.body(body).id
      pts[name] = (bodies.index(bid), [0.0, 0.0, 0.0])
    return Chain(pos, quat, axis, joints, m.site_pos[s.id].tolist(), pts, [m.body(b).name for b in bodies])

  def save(self, path: str) -> None:
    with open(path, "w") as f:
      json.dump(self.__dict__, f, indent=1)

  @staticmethod
  def load(path: str) -> "Chain":
    with open(path) as f:
      return Chain(**json.load(f))


class ChainFK:
  """Batched FK: joint angles (by name) -> site (and extra points) position in the pelvis frame."""

  def __init__(self, chain: Chain, joint_names: list[str] | tuple[str, ...], device: str | torch.device = "cpu"):
    self.c = chain
    self.dev = device
    t = lambda x: torch.tensor(x, dtype=torch.float32, device=device)  # noqa: E731
    self.pos, self.quat, self.axis = t(chain.pos), t(chain.quat), t(chain.axis)
    self.site = t(chain.site_pos)
    # column of each chain joint in the input vector (-1: not given -> angle 0, e.g. a locked waist roll)
    self.col = [list(joint_names).index(j) if j in joint_names else -1 for j in chain.joints]
    self.pts = {k: (i, t(o)) for k, (i, o) in chain.points.items()}
    self.torso_idx = chain.bodies.index("torso_link") if "torso_link" in chain.bodies else 2

  def __call__(self, q: torch.Tensor) -> dict[str, torch.Tensor]:
    n = q.shape[0]
    p = torch.zeros(n, 3, device=q.device)
    r = torch.zeros(n, 4, device=q.device)
    r[:, 0] = 1.0
    out = {}
    for i in range(len(self.col)):
      p = p + _qrot(r, self.pos[i].expand(n, 3))
      r = _qmul(r, self.quat[i].expand(n, 4))
      if self.col[i] >= 0:
        h = 0.5 * q[:, self.col[i]]
        a = self.axis[i]
        r = _qmul(r, torch.stack([h.cos(), a[0] * h.sin(), a[1] * h.sin(), a[2] * h.sin()], -1))
      for k, (li, off) in self.pts.items():
        if li == i:
          out[k] = p + _qrot(r, off.expand(n, 3))
      if i == self.torso_idx:
        torso_p, torso_r = p, r
    out["site"] = p + _qrot(r, self.site.expand(n, 3))
    self.torso = (torso_p, torso_r)  # torso frame (moves with the waist) of the last call, pelvis frame
    return out

  def to_torso(self, pts: torch.Tensor) -> torch.Tensor:
    """Points from the pelvis frame into the torso frame of the last call."""
    tp, tr = self.torso
    inv = tr * torch.tensor([1.0, -1.0, -1.0, -1.0], device=tr.device)
    return _qrot(inv, pts - tp)


# --------------------------------------------------------------------------------------------------------------------
# Monitor
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class SafetyCfg:
  joint_names: tuple[str, ...]
  q_min: list[float]  # soft limits of the commanded joints (rad)
  q_max: list[float]
  dq_max: list[float]  # measured speed limit (rad/s)
  tau_max: list[float]  # measured torque limit (Nm)
  track_max: list[float]  # |q_cmd - q| limit (rad)
  cmd_step_max: list[float] | None = None  # max target change per control step (rad); backs up the rate limiter
  n_speed: int = 3  # consecutive control steps over the limit before a fault (50 Hz)
  n_torque: int = 10
  n_track: int = 15
  grace_steps: int = 10  # after clear(): speed / torque / tracking guards off while the arm settles (0.2 s)
  max_tilt: float = 0.35  # rad between body z and vertical
  max_frame_age: float = 0.5  # s
  # workspace box for the grasp site and the wrist, pelvis frame (m). z_min is a setup constant: table top height in
  # the pelvis frame minus a margin (measured once at the table; the policy never sees it).
  box_min: tuple[float, float, float] = (-0.20, -0.65, -0.40)
  box_max: tuple[float, float, float] = (0.75, 0.25, 0.70)
  # table keep-out (setup constants, pelvis frame, measured once at the table): beyond x >= floor_x the site and the
  # wrist must stay above floor_z (= table top - margin). None = off. May be overridden per env as tensors.
  floor_x: float | None = None
  floor_z: float | None = None
  floor_margin: float = 0.03  # floor_z = measured table top - floor_margin (the policy presses targets into the table)
  # own-body keep-out in the torso frame (moves with the waist), from the G1 collision model: torso capsule
  # (radius, z0, z1 of its axis) and head sphere (radius, z); the site and wrist must stay body_margin outside them
  torso_capsule: tuple[float, float, float] = (0.09, 0.08, 0.20)
  head_sphere: tuple[float, float] = (0.06, 0.43)
  body_margin: float = 0.03


class SafetyMonitor:
  def __init__(self, cfg: SafetyCfg, fk: ChainFK | None, num_envs: int, device: str | torch.device = "cpu",
               mode: str = "enforce"):
    assert mode in ("enforce", "observe")
    self.cfg, self.fk, self.mode, self.n, self.dev = cfg, fk, mode, num_envs, device
    t = lambda x: torch.tensor(x, dtype=torch.float32, device=device)  # noqa: E731
    self.q_min, self.q_max = t(cfg.q_min), t(cfg.q_max)
    self.dq_max, self.tau_max, self.track_max = t(cfg.dq_max), t(cfg.tau_max), t(cfg.track_max)
    self.box_min, self.box_max = t(cfg.box_min), t(cfg.box_max)
    self.step_max = None if cfg.cmd_step_max is None else t(cfg.cmd_step_max)
    nj = len(cfg.joint_names)
    self.cnt_speed = torch.zeros(num_envs, nj, dtype=torch.long, device=device)
    self.cnt_torque = torch.zeros_like(self.cnt_speed)
    self.cnt_track = torch.zeros_like(self.cnt_speed)
    self.latched = torch.zeros(num_envs, dtype=torch.long, device=device)  # latched fault bits (0 = running)
    self.hold_q = torch.zeros(num_envs, nj, device=device)
    self.floor_x = None if cfg.floor_x is None else torch.full((num_envs,), cfg.floor_x, device=device)
    self.floor_z = None if cfg.floor_z is None else torch.full((num_envs,), cfg.floor_z, device=device)
    self.last_safe = torch.zeros(num_envs, nj, device=device)  # the target sent on the previous step
    self.has_safe = torch.zeros(num_envs, dtype=torch.bool, device=device)
    self.first_fault_step = torch.full((num_envs,), -1, dtype=torch.long, device=device)
    self.age = torch.zeros(num_envs, dtype=torch.long, device=device)  # steps since clear()
    self.t = 0

  def clear(self, env_ids: torch.Tensor | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    for c in (self.cnt_speed, self.cnt_torque, self.cnt_track):
      c[ids] = 0
    self.latched[ids] = 0
    self.has_safe[ids] = False
    self.first_fault_step[ids] = -1
    self.age[ids] = 0

  def body_clearance(self, pt: torch.Tensor) -> torch.Tensor:
    """Distance (m) of torso-frame points to the torso capsule / head sphere surfaces (negative = inside)."""
    r, z0, z1 = self.cfg.torso_capsule
    zc = pt[:, 2].clamp(z0, z1)
    d_t = torch.sqrt(pt[:, 0] ** 2 + pt[:, 1] ** 2 + (pt[:, 2] - zc) ** 2) - r
    hr, hz = self.cfg.head_sphere
    d_h = torch.sqrt(pt[:, 0] ** 2 + pt[:, 1] ** 2 + (pt[:, 2] - hz) ** 2) - hr
    return torch.minimum(d_t, d_h)

  def violation(self, q_cmd: torch.Tensor) -> torch.Tensor:
    """Workspace violation of a target (m, summed over the site and the wrist; 0 = allowed): distance outside the
    box, depth inside the body margin, depth below the table floor beyond the table's front face."""
    if self.fk is None:
      return torch.zeros(q_cmd.shape[0], device=q_cmd.device)
    c = self.cfg
    v = torch.zeros(q_cmd.shape[0], device=q_cmd.device)
    for p in self.fk(q_cmd).values():
      v = v + ((self.box_min - p).clamp(min=0) + (p - self.box_max).clamp(min=0)).sum(-1)
      v = v + (c.body_margin - self.body_clearance(self.fk.to_torso(p))).clamp(min=0)
      if self.floor_z is not None:
        v = v + (self.floor_z - p[:, 2]).clamp(min=0) * (p[:, 0] >= self.floor_x).float()
    return v

  def workspace_ok(self, q_cmd: torch.Tensor) -> torch.Tensor:
    return self.violation(q_cmd) <= 0.0

  def step(self, q: torch.Tensor, dq: torch.Tensor, tau: torch.Tensor, q_cmd: torch.Tensor, grav_b: torch.Tensor,
           frame_age: torch.Tensor, estop: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """One control step. Returns (safe arm target, flags this step). ``self.latched`` holds the latched faults."""
    c = self.cfg
    flags = torch.zeros(self.n, dtype=torch.long, device=q.device)
    # first call after clear(): the last safe target is the measured pose
    self.last_safe = torch.where(self.has_safe[:, None], self.last_safe, q)
    self.has_safe[:] = True

    # 1. joint limits (clamp)
    q_lim = torch.maximum(torch.minimum(q_cmd, self.q_max), self.q_min)
    if self.step_max is not None:  # target slew limit (a second copy of the controller's rate limiter)
      q_lim = self.last_safe + torch.maximum(torch.minimum(q_lim - self.last_safe, self.step_max), -self.step_max)
    flags |= LIMIT * ((q_lim - q_cmd).abs() > 1e-6).any(-1).long()
    # 2. workspace (reject the step, keep the last safe target)
    # a target outside the workspace is still taken if it goes no deeper than the last one (so an arm that starts
    # inside a keep-out, e.g. hanging below the table edge, can always move out of it)
    v_new = self.violation(q_lim)
    ws = (v_new <= 0.0) | (v_new <= self.violation(self.last_safe) + 1e-4)
    flags |= WORKSPACE * (v_new > 0.0).long()
    q_safe = torch.where(ws[:, None], q_lim, self.last_safe)

    # 3-5. sustained measured speed / torque / tracking error
    armed = (self.age >= c.grace_steps)[:, None]
    self.age += 1

    def sustained(cnt, over, n_req):
      cnt.copy_(torch.where(over & armed, cnt + 1, torch.zeros_like(cnt)))
      return (cnt >= n_req).any(-1)

    flags |= SPEED * sustained(self.cnt_speed, dq.abs() > self.dq_max, c.n_speed).long()
    flags |= TORQUE * sustained(self.cnt_torque, tau.abs() > self.tau_max, c.n_torque).long()
    flags |= TRACK * sustained(self.cnt_track, (self.last_safe - q).abs() > self.track_max, c.n_track).long()
    # 6. tilt: angle between gravity in the body frame and -z
    g = grav_b / grav_b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    tilt = torch.acos((-g[:, 2]).clamp(-1.0, 1.0))
    flags |= TILT * (tilt > c.max_tilt).long()
    # 7. camera watchdog / 8. e-stop
    stale = frame_age > c.max_frame_age
    flags |= CAMERA * stale.long()
    if estop is not None:
      flags |= ESTOP * estop.long()

    new_fault = (flags & LATCHING) != 0
    fresh = new_fault & (self.latched == 0)
    self.hold_q = torch.where(fresh[:, None], q, self.hold_q)
    self.first_fault_step = torch.where(fresh, torch.full_like(self.first_fault_step, self.t), self.first_fault_step)
    self.latched |= flags & LATCHING
    self.t += 1

    held = self.latched != 0
    out = torch.where(held[:, None], self.hold_q, q_safe)
    out = torch.where((stale & ~held)[:, None], self.last_safe, out)  # camera hold: keep the last safe target
    if self.mode == "observe":  # pass through; the reference for the next step is what was really sent
      out = q_cmd
    self.last_safe = out.clone()
    return out, flags


def tilt_from_quat(quat_wxyz: torch.Tensor) -> torch.Tensor:
  """Gravity direction in the body frame from an IMU orientation quaternion (w, x, y, z)."""
  inv = quat_wxyz * torch.tensor([1.0, -1.0, -1.0, -1.0], device=quat_wxyz.device)
  return _qrot(inv, torch.tensor([0.0, 0.0, -1.0], device=quat_wxyz.device).expand(quat_wxyz.shape[0], 3))


def default_cfg(joint_names: tuple[str, ...], q_range: torch.Tensor, soft: float = 0.95,
                cmd_vel: list[float] | None = None, dt: float = 0.02) -> SafetyCfg:
  """Defaults before calibration: soft limits at ``soft`` of the MJCF range; speed/torque/tracking from the
  controller (rate limiter 0.3-1.5 rad/s, arm_sdk effort limits). check_safety.py replaces them with measured values."""
  mid, half = q_range.mean(-1), 0.5 * (q_range[:, 1] - q_range[:, 0])
  lo, hi = (mid - soft * half).tolist(), (mid + soft * half).tolist()
  dq, tau, trk = [], [], []
  for j in joint_names:
    if j.startswith("waist"):
      dq.append(1.5), tau.append(60.0), trk.append(0.25)
    elif "wrist_pitch" in j or "wrist_yaw" in j:
      dq.append(5.0), tau.append(4.5), trk.append(0.5)
    else:
      dq.append(4.0), tau.append(20.0), trk.append(0.4)
  step = None if cmd_vel is None else [1.25 * v * dt for v in cmd_vel]
  return SafetyCfg(tuple(joint_names), lo, hi, dq, tau, trk, cmd_step_max=step)


__all__ = ["Chain", "ChainFK", "SafetyCfg", "SafetyMonitor", "default_cfg", "flag_names", "tilt_from_quat", "save_cfg", "load_cfg",
           "LIMIT", "WORKSPACE", "SPEED", "TORQUE", "TRACK", "TILT", "CAMERA", "ESTOP", "LATCHING"]


def save_cfg(cfg: SafetyCfg, path: str) -> None:
  with open(path, "w") as f:
    json.dump(cfg.__dict__, f, indent=1)


def load_cfg(path: str) -> SafetyCfg:
  with open(path) as f:
    d = json.load(f)
  d["joint_names"] = tuple(d["joint_names"])
  for k in ("box_min", "box_max", "torso_capsule", "head_sphere"):
    d[k] = tuple(d[k])
  return SafetyCfg(**d)
