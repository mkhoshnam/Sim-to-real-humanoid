"""Observation terms.

ACTOR (deployed on the robot) uses only raw sensors, processed by the code the robot runs:
  * joint encoders (pos/vel), its own previous action
  * ``imu``: raw gyro + accelerometer (MJCF sensors at imu_in_pelvis) -> ``g1pp.imu.GravityEstimator``
  * ``object_perception``: rendered colour + depth images -> camera model -> ``g1pp.perception`` (colour
    thresholds, depth centroid, FK of measured waist angles). No simulator labels, poses or orientation.
CRITIC (training only, discarded at deployment) additionally gets privileged simulator state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.sensor import CameraSensor, ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

from g1pp import imu as I
from g1pp import perception as P

from .events import task_state

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")


class object_perception:
  """Cube + plate position estimates in the pelvis frame from the head camera.

  Output (10): cube [x, y, z, valid, age_s], plate [x, y, z, valid, age_s];
  with ``cube_velocity`` (v13) 13: + cube [vx, vy, vz] from consecutive camera estimates (EstimateTracker).
  """

  def __init__(self, cfg: ObservationTermCfg, env: "ManagerBasedRlEnv"):
    p = cfg.params
    self.env = env
    self.cam: CameraSensor = env.scene[p["sensor_name"]]
    self.robot = env.scene["robot"]
    ccfg = self.cam.cfg
    self.K = P.Intrinsics.from_fovy(ccfg.width, ccfg.height, p["nominal_fovy"])
    self.rays = P.pixel_rays(self.K, env.device)
    self.seg_cfg = P.ColorSegCfg()
    ids, _ = self.robot.find_joints(WAIST_JOINTS, preserve_order=True)
    self.waist_ids = torch.tensor(ids, device=env.device)
    self.add_noise = p.get("add_noise", True)
    self.encoder_noise = p.get("encoder_noise", 0.005)
    self.min_pixels = p.get("min_pixels", 4)
    # world emulation of the camera (v17 can add AE lag / motion blur / depth warp via "camera_extra")
    self.noise = P.SimPerceptionNoise(P.SimPerceptionNoiseCfg(**p.get("camera_extra", {})), env.num_envs, env.device)
    if not self.add_noise:
      self.noise.cfg = P.SimPerceptionNoiseCfg.off()
    lat = tuple(p.get("latency_steps", (1, 4)))
    fp = p.get("frame_period", 2)
    tracker = P.RGBDTracker(env.num_envs, env.device, env.step_dt, cube_velocity=p.get("cube_velocity", False))
    self.stream = P.SimRGBDStream(tracker, fp, lat)
    self.cube_tr = tracker.cube
    self.frame_period = fp
    # V20 (opt-in): shape features of the object from the same colour mask and depth image
    self.shape_delay = None
    if p.get("shape", False):
      self.shape_delay = P.SimShapeDelay(self.stream, P.ShapeTracker(env.num_envs, env.device, env.step_dt))
    all_ids = torch.arange(env.num_envs, device=env.device)
    self.reset(all_ids)
    self.debug: dict[str, torch.Tensor] = {}

  def reset(self, env_ids=None):
    if env_ids is None or isinstance(env_ids, slice):
      env_ids = torch.arange(self.env.num_envs, device=self.env.device)
    self.noise.reset(env_ids)
    self.stream.reset(env_ids)
    if self.shape_delay is not None:
      self.shape_delay.reset(env_ids)

  def _raw_estimates(self):
    """Return cube and plate detections plus the sensor model's packet-delivery mask."""
    data = self.cam.data
    depth = self.noise.corrupt_depth(data.depth[..., 0])
    rgb = self.noise.corrupt_rgb(data.rgb[..., :3])
    m_cube, m_plate = P.color_masks(rgb, self.seg_cfg)  # the robot's own segmentation, on the camera image
    frame_ok = self.noise.frame_ok()
    self.debug["rgb"], self.debug["depth"] = rgb, depth
    self.debug["mask_cube"], self.debug["mask_plate"] = m_cube, m_plate
    waist_q = self.robot.data.joint_pos_biased[:, self.waist_ids]
    if self.add_noise:
      waist_q = waist_q + self.encoder_noise * torch.randn_like(waist_q)
    out = []
    for mask, name, band in ((m_cube, "cube", 0.05), (m_plate, "plate", 0.10)):
      c_opt, npx, valid = P.masked_centroid_optical(depth, mask, self.rays, self.min_pixels, band=band)
      c_pelvis = P.optical_to_pelvis(c_opt, waist_q)
      valid = valid & frame_ok
      out.append((c_pelvis, valid))
      self.debug[f"{name}_raw"] = c_pelvis
      self.debug[f"{name}_raw_valid"] = valid
      self.debug[f"{name}_npx"] = npx
      if name == "cube" and self.shape_delay is not None:
        # up direction: the IMU term's gravity estimate (computed earlier in the same observation pass)
        self.shape_packet = P.masked_shape(depth, mask, self.rays, c_opt, waist_q, self.env._g1pp_gravity)
    return out, frame_ok

  def __call__(self, env: "ManagerBasedRlEnv", **kwargs) -> torch.Tensor:
    if self.stream.capture_due:
      estimates, frame_ok = self._raw_estimates()
      if self.shape_delay is not None:
        env._g1pp_shape = self.shape_delay.update(self.shape_packet, frame_ok)
      return self.stream.update(estimates, frame_ok)
    if self.shape_delay is not None:
      env._g1pp_shape = self.shape_delay.update()
    return self.stream.update()


class imu:
  """Pelvis IMU as on the robot: [gyro (3) rad/s, gravity unit vector (3) from GravityEstimator]."""

  def __init__(self, cfg: ObservationTermCfg, env: "ManagerBasedRlEnv"):
    p = cfg.params
    m = env.sim.mj_model
    self.env = env
    s_g, s_a = m.sensor(p.get("gyro_sensor", "robot/imu_ang_vel")), m.sensor(p.get("acc_sensor", "robot/imu_lin_acc"))
    self.g_sl = slice(int(s_g.adr[0]), int(s_g.adr[0]) + 3)
    self.a_sl = slice(int(s_a.adr[0]), int(s_a.adr[0]) + 3)
    self.noise = I.SimImuNoise(env.num_envs, env.device)
    if not p.get("add_noise", True):
      self.noise.cfg = I.SimImuNoiseCfg(0.0, 0.0, 0.0, 0.0)
    self.est = I.GravityEstimator(env.num_envs, env.device, env.step_dt)
    self.reset(torch.arange(env.num_envs, device=env.device))

  def reset(self, env_ids=None):
    if env_ids is None or isinstance(env_ids, slice):
      env_ids = torch.arange(self.env.num_envs, device=self.env.device)
    self.noise.reset(env_ids)
    self.est.reset(env_ids)

  def __call__(self, env: "ManagerBasedRlEnv", **kwargs) -> torch.Tensor:
    sd = env.sim.data.sensordata
    gyro, acc = self.noise(sd[:, self.g_sl], sd[:, self.a_sl])
    gravity = self.est.update(gyro, acc)
    env._g1pp_gravity = gravity  # the robot's own estimate, also used by the camera shape features
    return torch.cat([gyro, gravity], dim=-1)


def object_shape(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """V20: camera shape features (perception.SHAPE_DIM), produced by ``object_perception(shape=True)`` which runs
  earlier in the actor group. Same frame latency and losses as the position estimates."""
  out = getattr(env, "_g1pp_shape", None)
  if out is None:  # observation manager probing the term size before the first camera pass
    return torch.zeros(env.num_envs, P.SHAPE_DIM, device=env.device)
  return out


##
# Privileged (critic-only) terms.
##


def _to_pelvis(env, pos_w: torch.Tensor) -> torch.Tensor:
  robot = env.scene["robot"]
  return quat_apply_inverse(robot.data.root_link_quat_w, pos_w - robot.data.root_link_pos_w)


def priv_object_state(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """True cube pos/quat/vel, plate pos, grasp-site pos (pelvis frame), table height, contacts."""
  robot, cube, plate = env.scene["robot"], env.scene["cube"], env.scene["plate"]
  grasp_w = robot.data.site_pos_w[:, robot.find_sites(("right_grasp",))[0][0]]
  cube_p = _to_pelvis(env, cube.data.root_link_pos_w)
  plate_p = _to_pelvis(env, plate.data.root_link_pos_w)
  grasp_p = _to_pelvis(env, grasp_w)
  cube_v = quat_apply_inverse(robot.data.root_link_quat_w, cube.data.root_link_lin_vel_w)
  st = task_state(env)
  table_rel = (st["table_h"] + env.scene.env_origins[:, 2] - robot.data.root_link_pos_w[:, 2])[:, None]
  th: ContactSensor = env.scene["thumb_cube"]
  fi: ContactSensor = env.scene["fingers_cube"]
  c_th = (th.data.found > 0).any(-1, keepdim=True).float()
  c_fi = (fi.data.found > 0).any(-1, keepdim=True).float()
  c_pa = (env.scene["palm_cube"].data.found > 0).any(-1, keepdim=True).float()
  return torch.cat([cube_p, cube.data.root_link_quat_w, cube_v, plate_p, grasp_p, cube_p - grasp_p,
                    plate_p - cube_p, table_rel, c_th, c_fi, c_pa], dim=-1)
