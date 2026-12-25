"""Robot side, step 62: which of a round's gauge readings to report, decided by a small network.

A reading is (reader, value as a fraction of the scale, the needle network's confidence, dial radius in pixels, viewing
angle). For each reading the network sees those numbers and how the other readings of both readers agree with it, and
predicts whether it is right (within 2 % of full scale). The robot reports the best one if the prediction passes the
line stored with the weights, else "not sure". Replaces the hand-set rule "two pictures agree".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

WEIGHTS = Path(__file__).resolve().parents[2] / "output" / "gauge_trust" / "net.pt"
READERS = ("gauge_net", "gauge_found")
TOL = 0.02
SIZE = 15


def features(readings: dict[str, list]) -> tuple[np.ndarray, np.ndarray]:
  """``readings[reader]`` = list of (value_frac, conf, radius_px, view_deg). Returns ([n, SIZE], values [n])."""
  flat = [(k, *r) for k, name in enumerate(READERS) for r in readings.get(name, [])]
  rows, values = [], []
  for j, (k, v, conf, radius, view) in enumerate(flat):
    row = [float(k), conf, -np.log(max(1.0 - conf, 1e-4)) / 9.0, radius / 100.0, view / 90.0]
    for other in (k, 1 - k):  # agreement within the same reader, then with the other one
      rest = [r for i, r in enumerate(flat) if i != j and r[0] == other]
      near = [r for r in rest if abs(r[1] - v) <= TOL]
      row += [min(len(near), 6) / 6.0, len(near) / max(len(rest), 1), max((r[2] for r in near), default=0.0),
              float(np.mean([r[2] for r in near])) if near else 0.0, min(len(rest), 8) / 8.0]
    rows.append(row)
    values.append(v)
  return np.asarray(rows, np.float32).reshape(-1, SIZE), np.asarray(values, np.float32)


class Net(nn.Module):
  def __init__(self):
    super().__init__()
    self.body = nn.Sequential(nn.Linear(SIZE, 48), nn.ELU(), nn.Linear(48, 48), nn.ELU(), nn.Linear(48, 1))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.body(x)[..., 0]


class Trust:
  def __init__(self, path: str | Path = WEIGHTS):
    d = torch.load(path, map_location="cpu", weights_only=True)
    self.net = Net()
    self.net.load_state_dict(d["model"])
    self.net.eval()
    self.line = float(d["line"])

  @torch.no_grad()
  def best(self, readings: dict[str, list]) -> tuple[float | None, float]:
    """(value fraction, predicted chance of being right) of the best reading; value None without readings."""
    x, values = features(readings)
    if not len(values):
      return None, 0.0
    p = torch.sigmoid(self.net(torch.from_numpy(x)))
    j = int(p.argmax())
    return float(values[j]), float(p[j])

  def answer(self, readings: dict[str, list]) -> float | None:
    value, p = self.best(readings)
    return value if p > self.line else None
