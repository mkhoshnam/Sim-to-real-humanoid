"""Goal A: a simulated inspection panel seen by the G1 head camera (world side only; the reader never sees this state).

The camera pose comes from the robot model (standing pose + waist angles). Glass glare is a mirror reflection of one
lamp in a flat pane in front of the dial, so it moves when the viewpoint moves. Sensor effects: exposure gain, noise,
blur and depth noise.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import mjlab  # noqa: F401  (loads the task packages first: importing g1pp.robot first is circular)
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from g1pp.gauge import GaugeSpec
from g1pp.robot import STAND_KEYFRAME

ROOT = Path(__file__).resolve().parents[2]
W, H = 1280, 720
FOVY = 42.0
F = (H / 2) / np.tan(np.radians(FOVY) / 2)
INTR = (F, F, W / 2, H / 2)
SPECS = ((0, 10), (0, 16), (0, 100), (0, 250), (-20, 80))


class Robot:
  """Camera pose of the standing robot for given waist angles and a small pelvis tilt."""

  def __init__(self):
    self.m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/g1_dex3/g1_dex3.xml"))
    self.d = mujoco.MjData(self.m)
    q = self.m.qpos0.copy()
    q[:3] = STAND_KEYFRAME.pos
    for j in range(self.m.njnt):
      for pat, val in STAND_KEYFRAME.joint_pos.items():
        if re.fullmatch(pat, self.m.joint(j).name):
          q[self.m.jnt_qposadr[j]] = val
    self.q = q
    self.adr = [int(self.m.joint(f"waist_{k}_joint").qposadr[0]) for k in ("yaw", "roll", "pitch")]
    self.d.qpos[:] = q
    mujoco.mj_kinematics(self.m, self.d)
    feet = [self.m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
    self.floor = min(float(self.d.geom_xpos[g][2] - self.m.geom_size[g][0]) for g in range(self.m.ngeom)
                     if self.m.geom_bodyid[g] in feet and self.m.geom_contype[g])

  def camera(self, waist, tilt=(0.0, 0.0)):
    """(position above the floor, MuJoCo camera rotation, pelvis rotation) for waist (yaw, roll, pitch)."""
    d, m = self.d, self.m
    d.qpos[:] = self.q
    for a, v in zip(self.adr, waist):
      d.qpos[a] = v
    qx, qy, quat = np.zeros(4), np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(qx, np.array([1.0, 0, 0]), tilt[0])
    mujoco.mju_axisAngle2Quat(qy, np.array([0, 1.0, 0]), tilt[1])
    mujoco.mju_mulQuat(quat, qx, qy)
    d.qpos[3:7] = quat
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)
    cid = m.camera("d435").id
    pos = d.cam_xpos[cid].copy()
    pos[2] -= self.floor
    R_pelvis = d.xmat[m.body("pelvis").id].reshape(3, 3).copy()
    return pos, d.cam_xmat[cid].reshape(3, 3).copy(), R_pelvis


def dial_png(spec: GaugeSpec, rng, size: int = 512) -> bytes:
  face = tuple(int(x) for x in rng.integers([215, 215, 200], [250, 250, 248]))
  ink = (int(rng.integers(10, 50)),) * 3
  im = Image.new("RGB", (size, size), face)
  dr = ImageDraw.Draw(im)
  c, R = size / 2, size / 2

  def pt(deg, r):
    return (c + r * R * np.cos(np.radians(deg)), c - r * R * np.sin(np.radians(deg)))

  majors = 5 if (spec.vmax - spec.vmin) in (10, 100, 250) else 4 if (spec.vmax - spec.vmin) == 16 else 5
  for i in range(majors * 5 + 1):
    deg = spec.start_deg - spec.sweep_deg * i / (majors * 5)
    big = i % 5 == 0
    dr.line([pt(deg, 0.78 if big else 0.82), pt(deg, 0.93)], fill=ink, width=9 if big else 4)
  font = ImageFont.load_default(size=int(size * 0.075))
  for i in range(majors + 1):
    deg = spec.start_deg - spec.sweep_deg * i / majors
    v = spec.vmin + (spec.vmax - spec.vmin) * i / majors
    dr.text(pt(deg, 0.66), f"{v:g}", fill=ink, font=font, anchor="mm")
  dr.text((c, c + 0.45 * R), str(rng.choice(["bar", "kPa", "deg C", "psi"])), fill=ink, font=font, anchor="mm")
  buf = io.BytesIO()
  im.save(buf, "PNG")
  return buf.getvalue()


def disc_mesh(name: str, radius: float, thick: float, n: int = 64) -> str:
  """Thin disc in the local y-z plane, front face towards -x, with texture coordinates."""
  a = np.linspace(0, 2 * np.pi, n, endpoint=False)
  ring = np.stack((radius * np.cos(a), radius * np.sin(a)), 1)  # (right as seen from the front, up)
  verts, uv = [], []
  for x in (0.0, thick):
    verts.append((x, 0.0, 0.0))
    uv.append((0.5, 0.5))
    for r_, u_ in ring:
      verts.append((x, -r_, u_))
      uv.append((0.5 + 0.5 * r_ / radius, 0.5 - 0.5 * u_ / radius))
  faces = []
  for i in range(n):
    j = (i + 1) % n
    f0, f1, b0, b1 = 1 + i, 1 + j, n + 2 + i, n + 2 + j
    faces += [(0, f1, f0), (n + 1, b0, b1), (f0, f1, b1), (f0, b1, b0)]
  fmt = lambda v: " ".join(f"{x:.6g}" for r_ in v for x in r_)  # noqa: E731
  return (f'<mesh name="{name}" inertia="shell" vertex="{fmt(verts)}" texcoord="{fmt(uv)}" '
          f'face="{fmt(faces)}"/>')


def sample_scene(rng) -> dict:
  vmin, vmax = SPECS[rng.integers(len(SPECS))]
  return {
    "spec": GaugeSpec(float(vmin), float(vmax)),
    "value": float(rng.uniform(vmin, vmax)),
    "height": float(rng.uniform(0.45, 1.15)),
    "dist": float(rng.uniform(0.5, 1.3)),
    "side": float(rng.uniform(-0.15, 0.15)),
    "yaw": float(np.radians(rng.uniform(-20, 20))),
    "radius": float(rng.uniform(0.045, 0.075)),
    "tilt": tuple(np.radians(rng.uniform(-2, 2, 2))),
    "panel": int(rng.integers(45, 175)),
    "needle_red": bool(rng.random() < 0.35),
    "ambient": float(rng.uniform(0.25, 0.55)),
    "diffuse": float(rng.uniform(0.25, 0.55)),
    "light_dir": [float(rng.uniform(0.4, 1.0)), float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-1.0, -0.2))],
    "gain": float(rng.uniform(0.45, 1.25)),
    "noise": float(rng.uniform(1.0, 6.0)),
    "blur": float(rng.uniform(0.0, 1.6)),
    "glare": bool(rng.random() < 0.35),
    "glare_at": rng.uniform(-1.1, 1.1, 2).tolist(),
    "glare_size": float(rng.uniform(0.008, 0.028)),
    "lamps": [(float(rng.uniform(-0.35, 0.35)), float(rng.uniform(-0.25, 0.3)), float(rng.uniform(0.012, 0.028)),
               rng.uniform(0, 1, 3).tolist()) for _ in range(rng.integers(0, 4))],
    "blank_disc": bool(rng.random() < 0.25),
    "tex_seed": int(rng.integers(1 << 30)),
  }


def frame_of(sc):
  """Dial centre, unit vectors right / up on the face and the normal towards the robot (world)."""
  c = np.array([sc["dist"], sc["side"], sc["height"]])
  n = np.array([-np.cos(sc["yaw"]), np.sin(sc["yaw"]), 0.0])
  up = np.array([0.0, 0.0, 1.0])
  right = np.cross(up, n)
  return c, right, up, n


class Panel:
  """One scene: build once, render from any camera pose."""

  def __init__(self, sc: dict):
    self.sc = sc
    rng = np.random.default_rng(sc["tex_seed"])
    spec, R = sc["spec"], sc["radius"]
    c, right, up, n = frame_of(sc)
    theta = np.radians(spec.start_deg - spec.sweep_deg * (sc["value"] - spec.vmin) / (spec.vmax - spec.vmin))
    half = np.degrees(sc["yaw"])
    p = sc["panel"] / 255
    ncol = "0.75 0.06 0.05 1" if sc["needle_red"] else "0.05 0.05 0.05 1"

    def at(du, dv, depth):  # a point du right, dv up, depth towards the robot
      return " ".join(f"{x:.5f}" for x in c + du * right + dv * up + depth * n)

    def yawed(w, h, t):
      return f'size="{t} {w} {h}" euler="0 0 {-half:.3f}"'

    geoms = [f'<geom type="box" {yawed(0.55, 0.45, 0.01)} pos="{at(0, 0, -0.03)}" rgba="{p} {p} {p * 1.03} 1"/>',
             f'<geom type="mesh" mesh="bezel" pos="{at(0, 0, -0.008)}" euler="0 0 {-half:.3f}" rgba="0.06 0.06 0.07 1"/>',
             f'<geom type="mesh" mesh="dial" material="dialm" pos="{at(0, 0, 0.001)}" euler="0 0 {-half:.3f}"/>']
    # needle and hub
    mid, length = 0.5 * (0.78 - 0.14) * R, 0.5 * (0.78 + 0.14) * R
    d = np.cos(theta) * right + np.sin(theta) * up
    pos = c + mid * d + 0.004 * n
    R_needle = np.column_stack((n, np.cross(d, n), d))  # local x = normal, z = along the needle
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R_needle.flatten())
    geoms.append(f'<geom type="box" size="0.001 {0.026 * R:.5f} {length:.5f}" pos="{pos[0]} {pos[1]} {pos[2]}" '
                 f'quat="{q[0]} {q[1]} {q[2]} {q[3]}" rgba="{ncol}"/>')
    geoms.append(f'<geom type="sphere" size="{0.07 * R:.5f}" pos="{at(0, 0, 0.001)}" rgba="0.12 0.12 0.12 1"/>')
    for du, dv, r, col in sc["lamps"]:
      if np.hypot(du, dv) > R * 1.25 + r + 0.02:
        geoms.append(f'<geom type="sphere" size="{r:.4f}" pos="{at(du, dv, -0.02)}" '
                     f'rgba="{col[0]:.2f} {col[1]:.2f} {col[2]:.2f} 1"/>')
    if sc["blank_disc"]:
      geoms.append(f'<geom type="mesh" mesh="blank" pos="{at(0.24, 0.12, -0.015)}" euler="0 0 {-half:.3f}" '
                   'rgba="0.92 0.92 0.9 1"/>')
    a, df, ld = sc["ambient"], sc["diffuse"], sc["light_dir"]
    xml = f"""<mujoco>
<visual><global offwidth="{W}" offheight="{H}"/><headlight ambient="{a} {a} {a}" diffuse="0.15 0.15 0.15" specular="0 0 0"/>
<map znear="0.01" zfar="30"/><quality offsamples="4"/></visual>
<asset><texture name="dialt" type="2d" file="dial.png"/><material name="dialm" texture="dialt" specular="0" shininess="0"/>
{disc_mesh("dial", R, 0.004)}{disc_mesh("bezel", R * 1.12, 0.008)}{disc_mesh("blank", 0.05, 0.01)}</asset>
<worldbody><light directional="true" dir="{ld[0]} {ld[1]} {ld[2]}" diffuse="{df} {df} {df}" specular="0 0 0" castshadow="false"/>
<geom type="plane" size="5 5 0.1" rgba="0.35 0.33 0.3 1"/>
{''.join(geoms)}
<camera name="cam" pos="0 0 1" fovy="{FOVY}"/></worldbody></mujoco>"""
    self.m = mujoco.MjModel.from_xml_string(xml, {"dial.png": dial_png(spec, rng)})
    self.d = mujoco.MjData(self.m)
    self.lamp = None

  def lamp_position(self, cam_pos):
    """Put the lamp so that, from the first viewpoint, its reflection falls at ``glare_at`` on the pane."""
    sc = self.sc
    c, right, up, n = frame_of(sc)
    P = c + 0.012 * n + sc["glare_at"][0] * sc["radius"] * right + sc["glare_at"][1] * sc["radius"] * up
    v = P - cam_pos
    r = v - 2 * (v @ n) * n
    self.lamp = P + 1.5 * r / np.linalg.norm(r)

  def render(self, renderer, cam_pos, cam_R, rng):
    """(rgb uint8, depth m) with the sensor effects. ``cam_R`` is the MuJoCo camera frame (x right, y up, z back)."""
    sc = self.sc
    cid = self.m.camera("cam").id
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, cam_R.flatten())
    self.m.cam_pos[cid], self.m.cam_quat[cid] = cam_pos, q
    mujoco.mj_forward(self.m, self.d)
    renderer.update_scene(self.d, camera="cam")
    rgb = renderer.render().astype(np.float32)
    renderer.enable_depth_rendering()
    renderer.update_scene(self.d, camera="cam")
    depth = renderer.render().astype(np.float32).copy()
    renderer.disable_depth_rendering()
    rgb *= sc["gain"]
    if sc["glare"] and self.lamp is not None:  # mirror reflection of the lamp in the pane
      c, right, up, n = frame_of(sc)
      P0 = c + 0.012 * n
      mir = cam_pos - 2 * ((cam_pos - P0) @ n) * n
      t = ((P0 - mir) @ n) / ((self.lamp - mir) @ n)
      P = mir + t * (self.lamp - mir)
      if 0 < t < 1 and np.linalg.norm(P - P0) < 1.7 * sc["radius"]:
        p = (P - cam_pos) @ cam_R
        u, v = W / 2 + F * p[0] / -p[2], H / 2 - F * p[1] / -p[2]
        sig = F * sc["glare_size"] / -p[2]
        yy, xx = np.mgrid[0:H, 0:W]
        blob = np.exp(-0.5 * (((xx - u) ** 2 + (yy - v) ** 2) / sig**2) ** 2)
        rgb += 330.0 * blob[..., None]
    if sc["blur"] > 0.2:
      rgb = ndimage.gaussian_filter(rgb, (sc["blur"], sc["blur"], 0))
    rgb += rng.normal(0, sc["noise"], rgb.shape)
    depth += rng.normal(0, 1, depth.shape).astype(np.float32) * 0.0015 * depth**2
    return np.clip(rgb, 0, 255).astype(np.uint8), depth
