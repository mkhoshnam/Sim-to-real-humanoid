"""Goal A, step 1: which gauges can the G1 head camera see? Geometry only (robot model + standing pose).

  uv run python scripts/inspect/visibility.py

A gauge is a vertical dial facing the robot, centre at height h (above the floor), straight ahead at a horizontal
distance d from the pelvis. "Seen" = the whole dial is inside the D435 colour image (69 x 42 deg, 1280 x 720).
Balance is a static check only: whole-body centre of mass over the foot contact area.
"""
import json
from pathlib import Path

import mjlab  # noqa: F401  (loads the task packages first: importing g1pp.robot first is circular)
import mujoco
import numpy as np

from g1pp.robot import STAND_KEYFRAME

ROOT = Path(__file__).resolve().parents[2]
W, H = 1280, 720
F = (H / 2) / np.tan(np.radians(42.0) / 2)
DIAL = 0.10  # m, a common industrial dial size

m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/g1_dex3/g1_dex3.xml"))
d = mujoco.MjData(m)


def pose(pitch: float):
  """Stand with the waist pitched (negative = lean back). Returns camera position, rotation, balance margin."""
  import re
  d.qpos[:] = m.qpos0
  d.qpos[:3] = STAND_KEYFRAME.pos
  for j in range(m.njnt):
    name = m.joint(j).name
    for pat, val in STAND_KEYFRAME.joint_pos.items():
      if re.fullmatch(pat, name):
        d.qpos[m.jnt_qposadr[j]] = val
  d.qpos[m.joint("waist_pitch_joint").qposadr[0]] = pitch
  mujoco.mj_kinematics(m, d)
  mujoco.mj_comPos(m, d)
  mujoco.mj_camlight(m, d)
  # feet: lowest collision geoms of the two ankle-roll bodies give the support range along x
  pts, low = [], []
  for side in ("left", "right"):
    b = m.body(f"{side}_ankle_roll_link").id
    for g in range(m.ngeom):
      if m.geom_bodyid[g] != b or not m.geom_contype[g]:
        continue
      c, r = d.geom_xpos[g], m.geom_size[g][0]
      assert m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_SPHERE), m.geom_type[g]
      half = m.geom_size[g][1] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
      axis = d.geom_xmat[g].reshape(3, 3)[:, 2]
      for end in (c - half * axis, c + half * axis):
        pts += [end[0] - r, end[0] + r]
        low.append(end[2] - r)
  pts = np.array(pts)
  com = d.subtree_com[m.body("pelvis").id]
  cid = m.camera("d435").id
  return d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3).copy(), \
    (float(com[0] - pts.min()), float(pts.max() - com[0])), float(min(low))


def view(cam, R, dist, height):
  a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
  rim = np.stack([np.full_like(a, dist), DIAL / 2 * np.cos(a), height + DIAL / 2 * np.sin(a)], 1)
  p = (rim - cam) @ R  # camera frame: x right, y up, z back
  if (p[:, 2] >= -0.05).any():
    return None
  u, v = W / 2 + F * p[:, 0] / -p[:, 2], H / 2 - F * p[:, 1] / -p[:, 2]
  if u.min() < 0 or u.max() > W or v.min() < 0 or v.max() > H:
    return None
  ray = cam - np.array([dist, 0, height])
  angle = np.degrees(np.arccos(-ray[0] / np.linalg.norm(ray)))  # 0 = seen face-on
  return float(max(u.max() - u.min(), v.max() - v.min())), float(angle)


lim = m.joint("waist_pitch_joint").range
out = {"dial_m": DIAL, "waist_pitch_range_rad": lim.tolist(), "poses": {}}
dists = np.arange(0.35, 2.01, 0.05)
heights = np.arange(0.20, 1.81, 0.05)
for label, pitch in (("upright", 0.0), ("lean back 10 deg", -np.radians(10)), ("lean back 20 deg", -np.radians(20)),
                     ("lean back 29 deg", float(lim[0]))):
  cam, R, (back, front), floor = pose(pitch)
  cam_h = cam[2] - floor
  cam = cam - np.array([0, 0, floor])
  seen = {}
  for h in heights:
    hits = [(x, *r) for x in dists if (r := view(cam, R, x, h)) is not None]
    if hits:
      seen[f"{h:.2f}"] = {"dist": [round(float(hits[0][0]), 2), round(float(hits[-1][0]), 2)],
                          "pixels": [round(min(q[1] for q in hits)), round(max(q[1] for q in hits))],
                          "angle_deg": [round(min(q[2] for q in hits)), round(max(q[2] for q in hits))]}
  hs = [float(k) for k in seen]
  out["poses"][label] = {"camera_height_m": round(float(cam_h), 3), "com_margin_back_front_m": [round(back, 3), round(front, 3)],
                         "heights_seen_m": [min(hs), max(hs)] if hs else None, "by_height": seen}
  print(f"{label:17s} camera {cam_h:.2f} m | balance margin back {100 * back:.1f} cm, front {100 * front:.1f} cm | "
        f"dial centre heights seen {min(hs):.2f}-{max(hs):.2f} m")
  for h in ("0.40", "0.60", "0.80", "1.00", "1.20", "1.40"):
    r = seen.get(h)
    print(f"    {h} m: " + (f"distance {r['dist'][0]}-{r['dist'][1]} m, dial {r['pixels'][0]}-{r['pixels'][1]} px, "
                            f"view angle {r['angle_deg'][0]}-{r['angle_deg'][1]} deg" if r else "not visible"))
for roll in (-15.0, 15.0):  # static sideways balance of the side lean used by the second view
  pose(-np.radians(20))
  d.qpos[m.joint("waist_roll_joint").qposadr[0]] = np.radians(roll)
  mujoco.mj_kinematics(m, d)
  mujoco.mj_comPos(m, d)
  ys = [d.geom_xpos[g][1] for g in range(m.ngeom) if m.geom_contype[g]
        and m.geom_bodyid[g] in [m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]]
  cy = float(d.subtree_com[m.body("pelvis").id][1])
  print(f"side lean {roll:+.0f} deg: centre of mass {100 * cy:+.1f} cm sideways, feet span {100 * min(ys):+.1f} to {100 * max(ys):+.1f} cm")
(ROOT / "output/inspect").mkdir(parents=True, exist_ok=True)
(ROOT / "output/inspect/visibility.json").write_text(json.dumps(out, indent=1))
