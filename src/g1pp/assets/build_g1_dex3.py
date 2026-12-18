"""Build the Unitree G1 (29 DoF) + Dex3-1 hands MJCF used by this project.

Why a custom file:
  * mjlab ships a well-tuned G1 (primitive collision capsules, motor armature from Unitree
    specs) but with rubber hands (no fingers).
  * MuJoCo Menagerie ships ``g1_with_hands.xml`` (Dex3-1 hands, derived from Unitree's
    official ``g1_29dof_with_hand_rev_1_0`` description) but with mesh collisions everywhere.
  We graft Menagerie's Dex3 hand subtrees onto mjlab's G1, replace the hand collision meshes by
  boxes fitted to the mesh bounding boxes (fast, robust contacts that also convert cleanly to
  USD for the Isaac sim-to-sim test), and add the head RealSense D435 camera at the pose given in
  Unitree's official URDF (``d435_joint``: torso_link, xyz=(0.0576235, 0.01753, 0.42987),
  rpy=(0, 0.8307767, 0)).

Run:  uv run python -m g1pp.assets.build_g1_dex3
Writes: assets/g1_dex3/g1_dex3.xml (+ meshes in assets/g1_dex3/assets/)
"""

from __future__ import annotations

import copy
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from mjlab import MJLAB_SRC_PATH

ROOT = Path(__file__).resolve().parents[3]
MJLAB_G1 = MJLAB_SRC_PATH / "asset_zoo" / "robots" / "unitree_g1" / "xmls" / "g1.xml"
MENAGERIE_G1 = ROOT / "third_party" / "mujoco_menagerie" / "unitree_g1" / "g1_with_hands.xml"
OUT_DIR = ROOT / "assets" / "g1_dex3"
OUT_XML = OUT_DIR / "g1_dex3.xml"

# Official Unitree mount of the head D435 (g1_29dof_with_hand_rev_1_0.urdf, d435_joint).
D435_POS = (0.0576235, 0.01753, 0.42987)
D435_PITCH = 0.8307767239493009  # rad, nose-down
# D435(i) colour stream FOV is ~69 x 42 deg. We align depth to colour (the object mask comes from
# the colour image on the real robot), so the perception camera uses the colour FOV.
D435_FOVY_DEG = 42.0

HAND_LINKS = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")


def _fmt(v) -> str:
  return " ".join(f"{float(x):.6g}" for x in v)


def _camera_quat() -> np.ndarray:
  """Quaternion (w,x,y,z) of a MuJoCo camera mounted like the URDF d435_link.

  URDF link frame: x forward, y left, z up.  MuJoCo camera: looks along -z, y is image-up,
  x is image-right.  So in the (unpitched) link frame: x_cam = -y, y_cam = +z, z_cam = -x.
  """
  m = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # columns: x_cam,y_cam,z_cam
  c, s = np.cos(D435_PITCH), np.sin(D435_PITCH)
  ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
  r = ry @ m
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, r.flatten())
  return q


def _hand_collision_boxes(side: str) -> dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
  """Fit one box per Menagerie hand collision mesh, expressed in its parent body's frame."""
  model = mujoco.MjModel.from_xml_path(str(MENAGERIE_G1))
  boxes: dict[str, list] = {}
  bodies = [f"{side}_wrist_yaw_link"] + [f"{side}_hand_{n}_link" for n in HAND_LINKS]
  for bname in bodies:
    bid = model.body(bname).id
    out = []
    for gid in range(model.ngeom):
      if model.geom_bodyid[gid] != bid or model.geom_contype[gid] == 0 and model.geom_conaffinity[gid] == 0:
        continue
      if model.geom_group[gid] != 3:
        continue
      gtype = model.geom_type[gid]
      if bname.endswith("wrist_yaw_link"):
        # keep only the palm mesh (the wrist link itself is covered by mjlab's capsules)
        if gtype != mujoco.mjtGeom.mjGEOM_MESH or "palm" not in model.mesh(model.geom_dataid[gid]).name:
          continue
      center_g, half = model.geom_aabb[gid, :3], model.geom_aabb[gid, 3:]
      rot = np.zeros(9)
      mujoco.mju_quat2Mat(rot, model.geom_quat[gid])
      center_b = model.geom_pos[gid] + rot.reshape(3, 3) @ center_g
      out.append((center_b, model.geom_quat[gid].copy(), half.copy()))
    boxes[bname] = out
  return boxes


def build() -> Path:
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  (OUT_DIR / "assets").mkdir(exist_ok=True)

  base = ET.parse(MJLAB_G1)
  broot = base.getroot()
  broot.set("model", "g1_29dof_dex3")
  hand = ET.parse(MENAGERIE_G1).getroot()

  basset = broot.find("asset")
  hasset = hand.find("asset")
  hand_meshes: list[str] = []
  for m in hasset.findall("mesh"):
    f = m.get("file")
    if "hand" in f and "rubber" not in f:
      name = m.get("name", Path(f).stem)
      ET.SubElement(basset, "mesh", name=name, file=f)
      hand_meshes.append(f)
  # drop rubber-hand meshes
  for m in list(basset.findall("mesh")):
    if "rubber" in m.get("file"):
      basset.remove(m)

  def find_body(root, name):
    for b in root.iter("body"):
      if b.get("name") == name:
        return b
    raise KeyError(name)

  for side in ("left", "right"):
    boxes = _hand_collision_boxes(side)
    bw = find_body(broot, f"{side}_wrist_yaw_link")
    hw = find_body(hand, f"{side}_wrist_yaw_link")
    # remove rubber hand visual + rubber hand collision capsule
    for g in list(bw.findall("geom")):
      if g.get("mesh", "").endswith("rubber_hand") or g.get("name") == f"{side}_hand_collision":
        bw.remove(g)
    # inertial of wrist_yaw_link incl. palm, from the with-hands description
    bw.remove(bw.find("inertial"))
    bw.insert(0, copy.deepcopy(hw.find("inertial")))
    # palm visual + palm collision box
    for g in hw.findall("geom"):
      if g.get("mesh", "").endswith("hand_palm_link") and g.get("class") == "visual":
        bw.append(copy.deepcopy(g))
    (c, q, h), = boxes[f"{side}_wrist_yaw_link"]
    ET.SubElement(bw, "geom", name=f"{side}_hand_palm_collision", **{"class": "collision"}, type="box",
                  pos=_fmt(c), quat=_fmt(q), size=_fmt(h))
    # finger subtrees
    for child in hw.findall("body"):
      sub = copy.deepcopy(child)
      for b in sub.iter("body"):
        bname = b.get("name")
        for g in list(b.findall("geom")):
          if g.get("class") != "visual":
            b.remove(g)
        for i, (c, q, h) in enumerate(boxes[bname]):
          link = bname.replace("_link", "")
          ET.SubElement(b, "geom", name=f"{link}_collision" + (f"{i}" if i else ""),
                        **{"class": "collision"}, type="box", pos=_fmt(c), quat=_fmt(q), size=_fmt(h))
      bw.append(sub)
    # sites: palm centre and grasp point between thumb and the two fingers (wrist_yaw frame).
    # The grasp point is the thumb/finger-pad midpoint at ~5.5 cm aperture along the open->close
    # synergy (scripts/dev/hand_synergy.py).
    for s in list(bw.findall("site")):
      bw.remove(s)
    sgn = 1.0 if side == "right" else -1.0
    ET.SubElement(bw, "site", name=f"{side}_palm", pos="0.08 0 0", size="0.01")
    ET.SubElement(bw, "site", name=f"{side}_grasp", pos=_fmt((0.135, 0.085 * sgn, 0.0)), size="0.01")

  # head camera on torso_link
  torso = find_body(broot, "torso_link")
  ET.SubElement(torso, "camera", name="d435", pos=_fmt(D435_POS), quat=_fmt(_camera_quat()),
                fovy=f"{D435_FOVY_DEG}")
  ET.SubElement(torso, "site", name="d435_site", pos=_fmt(D435_POS), size="0.01")

  # copy meshes
  mj_assets = MJLAB_G1.parent / "assets"
  for f in mj_assets.iterdir():
    if "rubber" not in f.name:
      shutil.copy2(f, OUT_DIR / "assets" / f.name)
  for f in hand_meshes:
    shutil.copy2(MENAGERIE_G1.parent / "assets" / f, OUT_DIR / "assets" / f)

  ET.indent(base, space="  ")
  base.write(OUT_XML)
  # sanity: compile
  model = mujoco.MjModel.from_xml_path(str(OUT_XML))
  print(f"wrote {OUT_XML}: nq={model.nq} nv={model.nv} njnt={model.njnt} ngeom={model.ngeom} "
        f"mass={model.body_subtreemass[1]:.2f} kg")
  return OUT_XML


if __name__ == "__main__":
  build()
