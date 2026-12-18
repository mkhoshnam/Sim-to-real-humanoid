from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .common import quantities

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def cube_dropped(env: "ManagerBasedRlEnv", below: float = 0.08) -> torch.Tensor:
  """Cube fell off the table (or was thrown)."""
  q = quantities(env)
  return q.cube_w[:, 2] < q.rest_z - below


def robot_fell(env: "ManagerBasedRlEnv", min_height: float = 0.55, max_tilt: float = 0.5) -> torch.Tensor:
  r = env.scene["robot"]
  tilt = torch.acos((-r.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
  return (r.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] < min_height) | (tilt > max_tilt)
