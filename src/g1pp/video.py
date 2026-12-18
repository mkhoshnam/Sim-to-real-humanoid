"""Offscreen video of one env (CPU MuJoCo renderer, Mesa EGL so it never touches the shared GPUs)."""

from __future__ import annotations

import os


def use_cpu_gl() -> None:
  os.environ.setdefault("MUJOCO_GL", "egl")
  os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
  mesa = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
  if os.path.exists(mesa):
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", mesa)
    os.environ.setdefault("EGL_PLATFORM", "surfaceless")


class EnvVideo:
  def __init__(self, env, env_id: int = 0, width: int = 640, height: int = 480, distance: float = 1.7,
               azimuth: float = 210.0, elevation: float = -25.0):
    import mujoco
    import numpy as np

    self.mujoco, self.np = mujoco, np
    self.env, self.e = env, env_id
    self.m = env.sim.mj_model
    self.d = mujoco.MjData(self.m)
    self.r = mujoco.Renderer(self.m, height, width)
    self.cam = mujoco.MjvCamera()
    self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation
    self.opt = mujoco.MjvOption()
    self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    self.frames = []

  def _sync(self):
    sd = self.env.sim.data
    self.d.qpos[:] = sd.qpos[self.e].cpu().numpy()
    self.d.qvel[:] = sd.qvel[self.e].cpu().numpy()
    if self.m.nmocap:
      self.d.mocap_pos[:] = sd.mocap_pos[self.e].cpu().numpy()
      self.d.mocap_quat[:] = sd.mocap_quat[self.e].cpu().numpy()
    self.mujoco.mj_forward(self.m, self.d)

  def capture(self, overlay=None):
    np = self.np
    self._sync()
    torso = self.d.body("robot/torso_link").xpos
    self.cam.lookat[:] = torso + np.array([0.25, -0.05, -0.25])
    self.r.update_scene(self.d, self.cam, self.opt)
    img = self.r.render().copy()
    if overlay is not None:  # small inset (e.g. head-camera depth), uint8 HxWx3
      h, w = overlay.shape[:2]
      img[-h - 8:-8, -w - 8:-8] = overlay
    self.frames.append(img)

  def save(self, path: str, fps: int = 25):
    import imageio

    imageio.mimsave(path, self.frames, fps=fps, macro_block_size=1)
    self.frames = []


def depth_inset(depth_hw, mask_cube=None, mask_plate=None, scale: int = 3, max_d: float = 1.5):
  import numpy as np

  d = np.clip(depth_hw / max_d, 0, 1)
  img = np.stack([d, d, d], -1)
  if mask_cube is not None:
    img[mask_cube] = [1.0, 0.1, 0.1]
  if mask_plate is not None:
    img[mask_plate] = [0.2, 0.4, 1.0]
  img = (img * 255).astype(np.uint8)
  return np.kron(img, np.ones((scale, scale, 1), dtype=np.uint8))


def robot_view_inset(rgb_hw3, depth_hw, mask_cube, mask_plate, scale: int = 2, max_d: float = 1.5):
  """What the policy's perception sees: camera-model colour image above depth with the robot's own colour masks."""
  import numpy as np

  col = np.clip(rgb_hw3, 0, 255).astype(np.uint8)
  dep = depth_inset(depth_hw, mask_cube, mask_plate, scale=1, max_d=max_d)
  img = np.concatenate([col, dep], 0)
  return np.kron(img, np.ones((scale, scale, 1), dtype=np.uint8))
