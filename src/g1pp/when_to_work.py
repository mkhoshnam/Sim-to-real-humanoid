"""Robot side, step 60: a small network decides when to stop walking and start working.

It predicts "if I start working now, will the job succeed?" from the steering policy's own inputs (IMU, waist, own
commands, walking clock, the camera's estimate of switch plate and lever) now, 0.25 s ago and 0.5 s ago. Learned from
trial and error: started at random moments in simulation, told only whether the switch ended up turned (the same
signal a reward gives). No position, pose or other simulator value is an input or a training answer.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

WEIGHTS = Path(__file__).resolve().parents[2] / "output" / "when_to_work" / "net.pt"
LAGS = (0.0, 0.25, 0.5)  # seconds


class History:
  """The last half second of the steering observation, per robot."""

  def __init__(self, num_envs: int, size: int, dt: float, device):
    self.lags = [round(x / dt) for x in LAGS]
    self.buf = torch.zeros(max(self.lags) + 1, num_envs, size, device=device)
    self.n = 0

  def push(self, obs: torch.Tensor) -> torch.Tensor:
    """Store this step's observation and return the stacked features [num_envs, size * len(LAGS)]."""
    k = len(self.buf)
    if self.n == 0:
      self.buf[:] = obs
    self.buf[self.n % k] = obs
    self.n += 1
    return torch.cat([self.buf[(self.n - 1 - lag) % k] for lag in self.lags], dim=-1)


class Net(nn.Module):
  def __init__(self, size: int):
    super().__init__()
    self.register_buffer("mean", torch.zeros(size))
    self.register_buffer("std", torch.ones(size))
    self.body = nn.Sequential(nn.Linear(size, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 1))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.body((x - self.mean) / self.std)[..., 0]


class WhenToWork:
  def __init__(self, path: str | Path = WEIGHTS, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=True)
    self.net = Net(len(d["model"]["mean"])).to(device)
    self.net.load_state_dict(d["model"])
    self.net.eval()

  @torch.no_grad()
  def chance(self, features: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(self.net(features))
