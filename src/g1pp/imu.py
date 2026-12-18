"""Gravity direction from the raw pelvis IMU (gyro + accelerometer): shared sim / real code.

The policy's ``imu_gravity`` input is the output of this filter, never the simulator's orientation:

  real robot:  LowState.imu_state.gyroscope [rad/s] and .accelerometer [m/s^2] (pelvis IMU) -> GravityEstimator
  simulation:  MuJoCo gyro / accelerometer sensors at ``imu_in_pelvis`` (Isaac: ImuCfg at the same frame) ->
               ``SimImuNoise`` (per-episode bias, white noise) -> the same GravityEstimator

Complementary filter on the unit gravity vector g in the IMU frame (g = (0, 0, -1) when upright):
  predict  g <- g - dt * (w x g)            (gravity is fixed in the world, the body rotates by w)
  correct  g <- g + k w (g_acc - g)       g_acc = -a / |a|,  w = exp(-((|a| - 9.81) / acc_sigma)^2)
  renormalise. It starts upright (the policy is switched on while the robot stands) unless the first
  accelerometer sample is close to 1 g, in which case it starts from that sample.
Runs once per control step (50 Hz) with the latest samples, in simulation and on the robot.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

G = 9.81


@dataclass
class GravityEstimatorCfg:
  k: float = 0.04  # accelerometer correction gain per step (time constant ~0.5 s at 50 Hz)
  acc_sigma: float = 3.0  # m/s^2: down-weight the accelerometer when the specific force is far from g
  init_gate: float = 1.0  # m/s^2: start from the first sample only if | |a| - g | is below this


class GravityEstimator:
  def __init__(self, num_envs: int, device, dt: float, cfg: GravityEstimatorCfg | None = None):
    self.cfg = cfg or GravityEstimatorCfg()
    self.dt = dt
    self.g = torch.zeros(num_envs, 3, device=device)
    self.g[:, 2] = -1.0
    self.init = torch.zeros(num_envs, dtype=torch.bool, device=device)

  def reset(self, env_ids: torch.Tensor):
    self.init[env_ids] = False
    self.g[env_ids] = torch.tensor([0.0, 0.0, -1.0], device=self.g.device)

  def update(self, gyro: torch.Tensor, acc: torch.Tensor) -> torch.Tensor:
    """gyro [B,3] rad/s, acc [B,3] m/s^2 (specific force, +9.81 up at rest) -> gravity unit vector [B,3]."""
    n = acc.norm(dim=-1, keepdim=True)
    g_acc = -acc / n.clamp(min=1e-3)
    dev = (n - G) / self.cfg.acc_sigma
    w = torch.exp(-dev.square())
    g = self.g - self.dt * torch.linalg.cross(gyro, self.g)
    g = g + self.cfg.k * w * (g_acc - g)
    up = torch.zeros_like(g)
    up[:, 2] = -1.0
    first = torch.where(((n - G).abs() < self.cfg.init_gate), g_acc, up)
    g = torch.where(self.init[:, None], g, first)  # first sample after (re)start
    self.g = g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    self.init[:] = True
    return self.g


@dataclass
class SimImuNoiseCfg:
  gyro_bias: float = 0.02  # rad/s, per-episode constant per axis
  gyro_noise: float = 0.02  # rad/s white noise sigma
  acc_bias: float = 0.15  # m/s^2 per axis
  acc_noise: float = 0.15  # m/s^2 white noise sigma


class SimImuNoise:
  """Simulation-only IMU imperfections applied to the raw MuJoCo / Isaac sensor readings."""

  def __init__(self, num_envs: int, device, cfg: SimImuNoiseCfg | None = None):
    self.cfg = cfg or SimImuNoiseCfg()
    self.gb = torch.zeros(num_envs, 3, device=device)
    self.ab = torch.zeros(num_envs, 3, device=device)

  def reset(self, env_ids: torch.Tensor):
    k = len(env_ids)
    c = self.cfg
    dev = self.gb.device
    self.gb[env_ids] = (torch.rand(k, 3, device=dev) * 2 - 1) * c.gyro_bias
    self.ab[env_ids] = (torch.rand(k, 3, device=dev) * 2 - 1) * c.acc_bias

  def __call__(self, gyro: torch.Tensor, acc: torch.Tensor):
    c = self.cfg
    return (gyro + self.gb + c.gyro_noise * torch.randn_like(gyro),
            acc + self.ab + c.acc_noise * torch.randn_like(acc))
