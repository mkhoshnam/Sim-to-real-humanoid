"""World side of the full inspection round (step 58): a pressure-gauge on the same panel as the selector switch.

Only the world: visual geometry. The gauge has no collision and the policies' pictures show it as a plain disc (their
camera draws no textures). The reading is done on full-resolution stills of the head camera, rendered with textures
(``scripts/eval_round.py --gauge``); the needle's angle and the face are set per round just before rendering.
"""

from __future__ import annotations

import atexit
import dataclasses
import math
import shutil
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from g1pp.tasks.switch import mdp as sw
from g1pp.tasks.switch.env_cfg import switch_cfg

RADIUS = 0.06
CENTRE = np.array((0.0, 0.20, 0.07))  # panel frame: +x into the panel, +y the robot's left, +z up
FACE_X = 0.002  # the panel's front face


def _quat(m: np.ndarray) -> np.ndarray:
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, np.asarray(m, dtype=np.float64).flatten())
  return q


def frame() -> np.ndarray:
  """Columns: right as the robot sees the dial, up, normal towards the robot (panel frame)."""
  return np.array(((0.0, 0.0, -1.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))


NEEDLE_TAIL = 0.10  # fraction of the radius behind the pivot


def needle_size(length: float, half_width: float) -> tuple[float, float, float]:
  """Half sizes of the needle box; ``length`` and ``half_width`` are fractions of the dial radius."""
  return (RADIUS * (length + NEEDLE_TAIL) / 2, RADIUS * half_width, 0.0007)


def needle_pose(frac: float, start_deg: float, sweep_deg: float, length: float = 0.7):
  """(position, quaternion) of the needle geom in the panel frame for a value at ``frac`` of the scale."""
  th = math.radians(start_deg - sweep_deg * frac)
  c, s = math.cos(th), math.sin(th)
  R = frame() @ np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))
  centre = CENTRE + (FACE_X - 0.0045, 0.0, 0.0)
  return centre + R[:, 0] * RADIUS * (length - NEEDLE_TAIL) / 2, _quat(R)


def gauge_switch_spec(faces: list[bytes]) -> mujoco.MjSpec:
  """The switch panel of ``switch_spec`` plus a gauge. ``faces``: PNG pictures of dial faces (materials face0..)."""
  spec = sw.switch_spec()
  panel = spec.body("panel")
  folder = Path(tempfile.mkdtemp(prefix="g1pp_faces_"))  # MuJoCo reads textures from files; kept until exit
  atexit.register(shutil.rmtree, folder, True)
  for i, png in enumerate(faces):
    path = folder / f"face{i}.png"
    path.write_bytes(png)
    spec.add_texture(name=f"face{i}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(path))
    mat = spec.add_material(name=f"face{i}", specular=0.0, shininess=0.0)
    textures = list(mat.textures)
    textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"face{i}"
    mat.textures = textures
  n = 48
  a = np.linspace(0, 2 * np.pi, n, endpoint=False)
  xy = np.concatenate((np.zeros((1, 2)), np.stack((np.cos(a), np.sin(a)), 1)))
  verts = np.column_stack((xy * RADIUS, np.where(np.arange(n + 1) == 0, 0.0005, 0.0)))
  uv = np.column_stack((0.5 + 0.5 * xy[:, 0], 0.5 - 0.5 * xy[:, 1]))
  tri = np.array([(0, 1 + i, 1 + (i + 1) % n) for i in range(n)])
  spec.add_mesh(name="dial", uservert=verts.flatten().tolist(), usertexcoord=uv.flatten().tolist(),
                userface=tri.flatten().tolist(), userfacetexcoord=tri.flatten().tolist(),
                inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
  vis = {"contype": 0, "conaffinity": 0, "group": 0, "density": 0.0}
  F = frame()
  panel.add_geom(name="bezel_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(RADIUS * 1.12, 0.001, 0.0),
                 pos=CENTRE + (FACE_X - 0.0012, 0.0, 0.0), quat=_quat(F), rgba=(0.08, 0.08, 0.09, 1.0), **vis)
  panel.add_geom(name="dial_vis", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="dial", material="face0",
                 pos=CENTRE + (FACE_X - 0.0028, 0.0, 0.0), quat=_quat(F), **vis)
  pos, q = needle_pose(0.0, 225.0, 270.0)
  panel.add_geom(name="needle_vis", type=mujoco.mjtGeom.mjGEOM_BOX, size=needle_size(0.7, 0.026),
                 pos=pos, quat=q, rgba=(0.05, 0.05, 0.05, 1.0), **vis)
  return spec


def with_gauge(cfg, faces: list[bytes]):
  base = switch_cfg()
  cfg.scene.entities = {**cfg.scene.entities,
                        "switch": dataclasses.replace(base, spec_fn=lambda: gauge_switch_spec(faces))}
  return cfg
