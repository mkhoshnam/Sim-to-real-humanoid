"""Props: table (mocap, posed per episode), cube and plate (free rigid bodies).

Colours matter only for the real-robot analogue: the cube is red and the plate blue so that a
simple colour segmentation (or any detector) gives the masks the perception module consumes.
"""

from __future__ import annotations

import mujoco

CUBE_HALF = 0.025  # 5 cm cube (randomised +-10% per env at startup)
TINY = 0.003  # half size of the inactive shape (v17 object variety), hidden inside the active one
PLATE_HALF = (0.08, 0.08, 0.006)  # 16 x 16 cm, 1.2 cm thick tray/coaster
TABLE_HALF = (0.30, 0.55, 0.50)  # 60 x 110 cm top; block extends 1 m down (top height set by its pose)


def table_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  b = spec.worldbody.add_body(name="table", mocap=True)
  b.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=TABLE_HALF,
             rgba=(0.55, 0.45, 0.35, 1.0), friction=(0.8, 0.005, 0.0001))
  return spec


def cube_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  b = spec.worldbody.add_body(name="cube")
  b.add_freejoint(name="cube_joint")
  b.add_geom(name="cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=(CUBE_HALF,) * 3, mass=0.1,
             rgba=(0.85, 0.1, 0.1, 1.0), friction=(1.0, 0.005, 0.0001), condim=4)
  # v17 object variety: a cylinder in the same body. Per env one shape is active and the other is shrunk to a few mm
  # inside it (`events.object_shapes`); without that event the cylinder stays tiny and changes nothing.
  b.add_geom(name="cyl_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(TINY, TINY, 0.0), mass=0.001,
             rgba=(0.85, 0.1, 0.1, 1.0), friction=(1.0, 0.005, 0.0001), condim=4)
  return spec


def plate_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  b = spec.worldbody.add_body(name="plate")
  b.add_freejoint(name="plate_joint")
  b.add_geom(name="plate_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=PLATE_HALF, mass=0.3,
             rgba=(0.1, 0.25, 0.85, 1.0), friction=(0.8, 0.005, 0.0001))
  return spec


def pusher_spec() -> mujoco.MjSpec:
  """v13: visual-only stand-in for the hand / stick that pushes the cube (no collision; mocap, posed by the pusher
  event). Rendered by the head camera (group 0), so it occludes the cube and can look like it (skin tones)."""
  spec = mujoco.MjSpec()
  b = spec.worldbody.add_body(name="pusher", mocap=True, pos=(0.0, 0.0, -3.0))
  b.add_geom(name="pusher_geom", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=(0.022, 0.09, 0.0),
             rgba=(0.8, 0.6, 0.5, 1.0), contype=0, conaffinity=0, group=0)
  return spec
