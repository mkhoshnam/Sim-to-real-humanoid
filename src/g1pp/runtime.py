"""Robot-side policy core: deploy_spec.json + policy.onnx -> joint targets, from real sensor values only.

No simulator, no hardware library: the robot driver (Unitree SDK) feeds measurements in and sends the targets out;
the same object runs inside MuJoCo for the equivalence check (``scripts/dev/check_runtime.py``).

Per 50 Hz policy tick::

  rt = PolicyRuntime("output/deploy/v17b5400")      # folder with policy.onnx + deploy_spec.json
  rt.reset()                                         # at the start of every trial (hidden state, filters, commands)
  out = rt.step(q, dq, gyro, acc, objects)           # q, dq: [B, n] in rt.joint_names order (encoder readings)
  # out.arm_cmd   [B, 9]  rate-limited arm targets (rt.arm_names); out.arm_prev: previous ones
  #                       (with arm_target_interpolation, send arm_prev + w*(arm_cmd-arm_prev), w = k/K over the tick)
  # out.hand      [B, 7]  Dex3 right-hand targets (rt.grasp_names)
  # out.held      [B, m]  targets for every other joint (rt.held_names) = default pose
  # then the safety monitor (g1pp.safety.SafetyMonitor) filters arm_cmd before it is sent.

``objects`` [B, 13] are the camera features from ``g1pp.perception`` (cube xyz, valid, age, plate xyz, valid, age,
cube velocity), exactly as on the robot. ``gyro`` / ``acc``: raw pelvis IMU (rad/s, m/s^2 specific force).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from g1pp import imu as I


class OnnxPolicy:
  """The exported ONNX graph run with torch (MLP or GRU actor); carries the GRU hidden state per batch row."""

  def __init__(self, path: str | Path, device: str | torch.device = "cpu"):
    import onnx
    from onnx import numpy_helper

    self._nh = numpy_helper
    self._onnx = onnx
    self.dev = torch.device(device)
    m = onnx.load(str(path))
    self.inits = {t.name: torch.tensor(numpy_helper.to_array(t).copy(), device=self.dev) for t in m.graph.initializer}
    self.nodes = list(m.graph.node)
    self.inp, self.out = m.graph.input[0].name, m.graph.output[0].name
    self.h_name = m.graph.input[1].name if len(m.graph.input) > 1 else None
    self.h_out = m.graph.output[1].name if len(m.graph.output) > 1 else None
    self.hidden = None
    if self.h_name is not None:
      g = next(n for n in self.nodes if n.op_type == "GRU")
      self.hidden = int(next(onnx.helper.get_attribute_value(a) for a in g.attribute if a.name == "hidden_size"))
    self.h: torch.Tensor | None = None

  @property
  def recurrent(self) -> bool:
    return self.h_name is not None

  def reset(self, rows: torch.Tensor | None = None) -> None:
    if self.h is None:
      return
    if rows is None:
      self.h.zero_()
    else:
      self.h[:, rows] = 0.0

  def __call__(self, x: torch.Tensor) -> torch.Tensor:
    v = dict(self.inits)
    v[self.inp] = x
    if self.recurrent:
      if self.h is None or self.h.shape[1] != x.shape[0]:
        self.h = torch.zeros(1, x.shape[0], self.hidden, device=self.dev)
      v[self.h_name] = self.h
    for n in self.nodes:
      a = {at.name: self._onnx.helper.get_attribute_value(at) for at in n.attribute}
      i = [v[k] if k else None for k in n.input]
      op = n.op_type
      if op == "Gemm":
        A, B = i[0], i[1]
        A = A.T if a.get("transA", 0) else A
        B = B.T if a.get("transB", 0) else B
        y = a.get("alpha", 1.0) * (A @ B)
        if len(i) > 2 and i[2] is not None:
          y = y + a.get("beta", 1.0) * i[2]
      elif op == "Elu":
        y = torch.nn.functional.elu(i[0], alpha=a.get("alpha", 1.0))
      elif op == "Sub":
        y = i[0] - i[1]
      elif op == "Div":
        y = i[0] / i[1]
      elif op == "Add":
        y = i[0] + i[1]
      elif op == "Mul":
        y = i[0] * i[1]
      elif op == "Identity":
        y = i[0]
      elif op == "Constant":
        y = torch.tensor(self._nh.to_array(a["value"]).copy(), device=self.dev)
      elif op == "Unsqueeze":
        y = i[0]
        for ax in sorted(int(k) for k in i[1].reshape(-1).tolist()):
          y = y.unsqueeze(ax)
      elif op == "Squeeze":
        y = i[0]
        for ax in sorted((int(k) for k in i[1].reshape(-1).tolist()), reverse=True):
          y = y.squeeze(ax)
      elif op == "GRU":
        y, h = _gru(i, a)
        v[n.output[1]] = h
      else:
        raise NotImplementedError(op)
      v[n.output[0]] = y
    if self.recurrent:
      self.h = v[self.h_out]
    return v[self.out]


def _gru(i, a):
  """ONNX GRU (forward, linear_before_reset=1, gates z, r, h): X [T, B, in] -> Y [T, 1, B, H], h [1, B, H]."""
  assert a.get("linear_before_reset", 0) == 1
  X, W, R = i[0], i[1][0], i[2][0]
  H = R.shape[1]
  B = i[3][0] if len(i) > 3 and i[3] is not None else torch.zeros(6 * H, device=X.device)
  h = i[5][0] if len(i) > 5 and i[5] is not None else torch.zeros(X.shape[1], H, device=X.device)
  Wb, Rb = B[:3 * H], B[3 * H:]
  ys = []
  for t in range(X.shape[0]):
    gx, gh = X[t] @ W.T + Wb, h @ R.T + Rb
    z = torch.sigmoid(gx[:, :H] + gh[:, :H])
    r = torch.sigmoid(gx[:, H:2 * H] + gh[:, H:2 * H])
    c = torch.tanh(gx[:, 2 * H:] + r * gh[:, 2 * H:])
    h = (1 - z) * c + z * h
    ys.append(h)
  return torch.stack(ys)[:, None], h[None]


@dataclass
class RuntimeOut:
  obs: torch.Tensor  # [B, 63] what the policy saw
  action: torch.Tensor  # [B, 10] raw policy output
  arm_prev: torch.Tensor  # [B, 9] arm targets of the previous tick (interpolation start)
  arm_cmd: torch.Tensor  # [B, 9] rate-limited arm targets (encoder frame), before the safety monitor
  hand: torch.Tensor  # [B, 7] right-hand targets
  held: torch.Tensor  # [B, m] other joints: default pose


class PolicyRuntime:
  def __init__(self, export_dir: str | Path, batch: int = 1, speed_scale: float | torch.Tensor | None = None,
               device: str | torch.device = "cpu"):
    d = Path(export_dir)
    self.spec = json.loads((d / "deploy_spec.json").read_text())
    self.policy = OnnxPolicy(d / "policy.onnx", device)
    self.dev = torch.device(device)
    self.B = batch
    sp, ob, ac = self.spec, self.spec["observation"], self.spec["action"]
    self.joint_names = list(sp["joints"].keys())
    idx = {n: k for k, n in enumerate(self.joint_names)}
    T = lambda x: torch.tensor(x, dtype=torch.float32, device=self.dev)  # noqa: E731
    self.default = T([sp["joints"][n]["default_pos"] for n in self.joint_names])
    self.obs_names = ob["obs_joint_names"]
    self.arm_names, self.grasp_names, self.held_names = ac["arm_joint_names"], ac["grasp_joint_names"], ac["held_joint_names"]
    L = lambda names: torch.tensor([idx[n] for n in names], dtype=torch.long, device=self.dev)  # noqa: E731
    self.i_obs, self.i_arm, self.i_grasp, self.i_held = L(self.obs_names), L(self.arm_names), L(self.grasp_names), L(self.held_names)
    order = [t["term"] for t in ob["order"]]
    assert order == ["joint_pos", "joint_vel", "imu", "last_action", "objects"], order
    assert ob["total_dim"] == 63, ob["total_dim"]
    self.dt = sp["timing"]["policy_dt"]
    self.arm_scale, self.arm_off = T(ac["arm_scale"]), T(ac["arm_offset"])
    s = ac["arm_speed_scale_deploy"] if speed_scale is None else speed_scale
    self.speed = (s.to(self.dev).reshape(-1, 1) if torch.is_tensor(s) else torch.full((batch, 1), float(s), device=self.dev))
    self.arm_step0 = T(ac["arm_max_vel_rad_s"]) * self.dt
    self.g_open, self.g_closed = T(ac["grasp_open"]), T(ac["grasp_closed"])
    self.g_step = ac["grasp_max_rate_per_s"] * self.dt
    e = ob["imu_estimator"]
    self.grav = I.GravityEstimator(batch, self.dev, self.dt, I.GravityEstimatorCfg(e["k"], e["acc_sigma"], e["init_gate"]))
    self.reset()

  def reset(self, rows: torch.Tensor | None = None) -> None:
    """Start of a trial: hand open, last action 0, arm command re-seeded from the encoders at the next step."""
    if rows is None:
      rows = torch.arange(self.B, device=self.dev)
      self.last = torch.zeros(self.B, 10, device=self.dev)
      self.arm = torch.zeros(self.B, len(self.arm_names), device=self.dev)
      self.gc = -torch.ones(self.B, 1, device=self.dev)
      self.seed = torch.ones(self.B, dtype=torch.bool, device=self.dev)
    self.last[rows] = 0.0
    self.gc[rows] = -1.0
    self.seed[rows] = True
    self.grav.reset(rows)
    self.policy.reset(rows)

  def observation(self, q, dq, gyro, acc, objects) -> torch.Tensor:
    g = self.grav.update(gyro, acc)
    jp = q[:, self.i_obs] - self.default[self.i_obs]
    return torch.cat([jp, dq[:, self.i_obs], gyro, g, self.last, objects], dim=-1)

  def step(self, q, dq, gyro, acc, objects) -> RuntimeOut:
    obs = self.observation(q, dq, gyro, acc, objects)
    a = self.policy(obs)
    if self.seed.any():  # first tick of a trial: the rate limiter starts at the measured arm position
      self.arm[self.seed] = q[self.seed][:, self.i_arm]
      self.seed[:] = False
    prev = self.arm.clone()
    desired = self.arm_off + self.arm_scale * a[:, :9]
    lim = self.arm_step0 * self.speed
    self.arm = self.arm + (desired - self.arm).clamp(-lim, lim)
    g = a[:, 9:10].clamp(-1.0, 1.0)
    self.gc = self.gc + (g - self.gc).clamp(-self.g_step, self.g_step)
    hand = self.g_open + (self.gc + 1.0) * 0.5 * (self.g_closed - self.g_open)
    self.last = a.clone()
    held = self.default[self.i_held].expand(q.shape[0], -1)
    return RuntimeOut(obs, a, prev, self.arm.clone(), hand, held)
