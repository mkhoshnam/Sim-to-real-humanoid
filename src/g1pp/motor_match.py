"""Reference-motor matching for a frozen policy (Step 42, opt-in; nothing uses this unless a runner flag asks for it).

A small command -> encoder model is fitted per commanded joint from FREE-SPACE motion, once for the motors the policy
was trained on (reference) and once for the motors it now runs on (local). At run time, with no other information:

  command side  send u + delta, chosen so that the local model follows the reference model driven by u;
  sensing side  give the policy  o - clip(p_local(sent) - p_reference(intended), +-b).

p_local and p_reference are rolled out from the commands only, so whatever the local model does not predict (a finger
stopped by an object) stays in the reading. If local == reference both corrections are exactly zero.

Inputs are the policy's own observation (encoders, last action) and its own actions. No simulator state.
"""

from __future__ import annotations

import json

import numpy as np
import torch

MODES = ("sense", "cmd", "both", "velpred")
B_POS, B_VEL, D_MAX = 0.3, 3.0, 0.2  # guards: rad, rad/s, rad
HORIZON, LAMBDA = 3, 0.02


class Spec:
  """Index bookkeeping and the robot's own command law, from deploy_spec.json."""

  def __init__(self, spec_path: str, speed: float, device):
    s = json.loads(open(spec_path).read())
    a, o, j = s["action"], s["observation"], s["joints"]
    names = o["obs_joint_names"]
    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=device)  # noqa: E731
    self.arm_names, self.hand_names = list(a["arm_joint_names"]), list(a["grasp_joint_names"])
    self.joints = self.arm_names + self.hand_names  # 9 arm (incl. waist yaw, pitch) + 7 hand
    self.n_arm, self.n = len(self.arm_names), len(self.joints)
    self.pos_idx = torch.tensor([names.index(n) for n in self.joints], device=device)
    self.vel_idx = self.pos_idx + len(names)
    self.last_idx = 2 * len(names) + 6  # start of last_action in the observation
    self.default = t([j[n]["default_pos"] for n in self.joints])
    self.scale, self.offset = t(a["arm_scale"]), t(a["arm_offset"])
    dt = s["timing"]["policy_dt"]
    self.arm_step = t(a["arm_max_vel_rad_s"]) * dt * speed
    self.g_open, self.g_closed = t(a["grasp_open"]), t(a["grasp_closed"])
    self.g_step = a["grasp_max_rate_per_s"] * dt


class Commands:
  """Rebuild the joint commands (relative to default) from the actions, exactly as the robot's controller does."""

  def __init__(self, sp: Spec, close_rate: float = 1.0, open_rate: float = 1.0):
    self.sp, self.cr, self.orr = sp, close_rate, open_rate
    self.arm = self.g = None

  def start(self, obs):
    sp = self.sp
    q = obs[:, sp.pos_idx]
    self.arm = q[:, :sp.n_arm] + sp.default[:sp.n_arm]  # the rate limiter starts at the encoder reading
    self.g = -torch.ones_like(q[:, :1])
    u0 = q.clone()
    u0[:, sp.n_arm:] = sp.g_open - sp.default[sp.n_arm:]
    return u0

  def step(self, act):
    sp = self.sp
    d = sp.offset + sp.scale * act[:, :sp.n_arm]
    self.arm = self.arm + torch.minimum(torch.maximum(d - self.arm, -sp.arm_step), sp.arm_step)
    g = act[:, -1:].clamp(-1, 1)
    self.g = self.g + (g - self.g).clamp(-sp.g_step * self.orr, sp.g_step * self.cr)
    hand = sp.g_open + (self.g + 1) * 0.5 * (sp.g_closed - sp.g_open)
    return torch.cat([self.arm, hand], -1) - sp.default


def pose_features(q_arm):
  """Gravity-load features from the COMMANDED absolute arm angles (order = deploy_spec arm_joint_names: waist yaw,
  waist pitch, shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw). -> (N, 22)."""
  a = q_arm[:, 1] + q_arm[:, 2]
  th = torch.cat([q_arm, torch.stack([a, a + q_arm[:, 5]], -1)], -1)
  return torch.cat([torch.sin(th), torch.cos(th)], -1)


class Model:
  """Per joint:  p[t+1] = c + a1 p[t] + a2 p[t-1] + b1 u[t] + b2 u[t-1] + b3 u[t-2] [+ W pose_features(u[t] + def)]
                 v[t+1] = d + e1 v[t] + e2 v[t-1] + f1 (p[t+1]-p[t]) + f2 (p[t]-p[t-1]) + f3 (u[t]-p[t])"""

  def __init__(self, P, V, W=None, default=None):
    self.P, self.V = P, V  # (J, 6), (J, 6)
    self.W, self.default = W, default  # optional (J, 22) pose terms (zero for the fingers) and default joint angles

  def pos(self, p1, p2, u1, u2, u3):
    P = self.P
    out = P[:, 0] + P[:, 1] * p1 + P[:, 2] * p2 + P[:, 3] * u1 + P[:, 4] * u2 + P[:, 5] * u3
    if self.W is not None:
      out = out + pose_features(u1[:, :9] + self.default[:9]) @ self.W.T
    return out

  def vel(self, v1, v2, p0, p1, p2, u1):
    V = self.V
    return V[:, 0] + V[:, 1] * v1 + V[:, 2] * v2 + V[:, 3] * (p0 - p1) + V[:, 4] * (p1 - p2) + V[:, 5] * (u1 - p1)


class Rollout:
  """Open-loop state of one model, driven by commands only (never reads a measurement after the start)."""

  def __init__(self, m: Model, p0, u0):
    self.m = m
    self.p1, self.p2 = p0.clone(), p0.clone()
    self.v1, self.v2 = torch.zeros_like(p0), torch.zeros_like(p0)
    self.u1, self.u2 = u0.clone(), u0.clone()  # the two commands before the next one

  def peek(self, u, horizon):
    """positions 1..horizon steps ahead if u is held."""
    p1, p2, u2, u3 = self.p1, self.p2, self.u1, self.u2
    out = []
    for _ in range(horizon):
      p = self.m.pos(p1, p2, u, u2, u3)
      out.append(p)
      p1, p2, u2, u3 = p, p1, u, u2
    return torch.stack(out)

  def step(self, u):
    p = self.m.pos(self.p1, self.p2, u, self.u1, self.u2)
    v = self.m.vel(self.v1, self.v2, p, self.p1, self.p2, u)
    self.p2, self.p1, self.v2, self.v1 = self.p1, p, self.v1, v
    self.u2, self.u1 = self.u1, u


class MotorMatch:
  """One object per batch of episodes. Per policy step: obs_in = observe(obs); a = policy(obs_in); d = command(a);
  send (usual command) + d. d is in radians, joint order = self.spec.joints."""

  def __init__(self, npz: str, mode: str, spec_path: str, speed: float, device, close_rate=1.0, open_rate=1.0):
    assert mode in MODES, mode
    z = np.load(npz)
    t = lambda k: torch.tensor(z[k], dtype=torch.float32, device=device)  # noqa: E731
    self.spec = Spec(spec_path, speed, device)
    assert [str(x) for x in z["joints"]] == self.spec.joints
    W = lambda k: t(k) if k in z.files else None  # noqa: E731
    self.ref = Model(t("ref_P"), t("ref_V"), W("ref_W"), self.spec.default)
    self.loc = Model(t("loc_P"), t("loc_V"), W("loc_W"), self.spec.default)
    self.mode = mode
    self.cmd = Commands(self.spec, close_rate, open_rate)
    self.t = 0
    s = self.loc.P
    a1, a2, b = s[:, 1], s[:, 2], s[:, 3:6]
    h1 = b[:, 0]
    h2 = a1 * h1 + b[:, 0] + b[:, 1]
    h3 = a1 * h2 + a2 * h1 + b.sum(-1)
    self.s = torch.stack([h1, h2, h3])[:HORIZON]  # response of the local model to a held unit command change

  def observe(self, obs):
    sp = self.spec
    if self.t == 0:
      u0 = self.cmd.start(obs)
      p0 = obs[:, sp.pos_idx]
      self.r_ref, self.r_loc = Rollout(self.ref, p0, u0), Rollout(self.loc, p0, u0)
    self.t += 1
    if self.mode == "cmd":
      return obs
    out = obs.clone()
    if self.mode == "velpred":
      out[:, sp.vel_idx] = self.r_ref.v1
    else:
      out[:, sp.pos_idx] = obs[:, sp.pos_idx] - (self.r_loc.p1 - self.r_ref.p1).clamp(-B_POS, B_POS)
      out[:, sp.vel_idx] = obs[:, sp.vel_idx] - (self.r_loc.v1 - self.r_ref.v1).clamp(-B_VEL, B_VEL)
    return out

  def command(self, act):
    u = self.cmd.step(act)
    delta = torch.zeros_like(u)
    if self.mode in ("cmd", "both"):
      base = self.r_loc.peek(u, HORIZON)
      e = self.r_ref.peek(u, HORIZON) - base
      s = self.s[:, None, :]
      if self.loc.W is not None:  # the pose terms also depend on the command: measure each arm joint's own response
        s = s.expand(-1, u.shape[0], -1).clone()
        for j in range(self.spec.n_arm):
          u2 = u.clone()
          u2[:, j] += 0.01
          s[:, :, j] = (self.r_loc.peek(u2, HORIZON)[:, :, j] - base[:, :, j]) / 0.01
      delta = ((s * e).sum(0) / ((s * s).sum(0) + LAMBDA)).clamp(-D_MAX, D_MAX)
    self.r_ref.step(u)
    self.r_loc.step(u + delta)
    return delta
