"""Kinematics cross-check, MuJoCo side: same configurations as output/isaac/kin_isaac.json, compare link poses
(pelvis frame). Prints per-link position error (mm) and rotation error (deg)."""

import json
import math
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/g1_dex3/g1_dex3.xml"))
d = mujoco.MjData(m)
data = json.loads((ROOT / "output/isaac/kin_isaac.json").read_text())
worst = {}
for k, c in enumerate(data):
  d.qpos[:] = 0
  d.qpos[3] = 1.0
  for n, v in c["q_actual"].items():
    d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
  mujoco.mj_kinematics(m, d)
  pel = m.body("pelvis").id
  Rp, pp = d.xmat[pel].reshape(3, 3), d.xpos[pel]
  for b, L in c["links"].items():
    i = m.body(b).id
    p_mj = Rp.T @ (d.xpos[i] - pp)
    e = np.linalg.norm(p_mj - np.array(L["pos"])) * 1000
    q_mj = np.zeros(4)
    mujoco.mju_mat2Quat(q_mj, (Rp.T @ d.xmat[i].reshape(3, 3)).flatten())
    dot = abs(float(np.dot(q_mj, np.array(L["quat"]))))
    ang = 2 * math.degrees(math.acos(min(1.0, dot)))
    w = worst.get(b, (0, 0))
    worst[b] = (max(w[0], e), max(w[1], ang))
  qerr = max(abs(c["q"][n] - c["q_actual"][n]) for n in c["q"])
  print(f"config {k}: max |q_cmd - q_isaac| = {qerr:.4f} rad")
print(f"{'link':32s} {'pos err mm':>10s} {'rot err deg':>11s}")
for b, (e, a) in sorted(worst.items(), key=lambda x: -x[1][0])[:15]:
  print(f"{b:32s} {e:10.2f} {a:11.2f}")
print("max over all links: pos %.2f mm, rot %.2f deg" % (max(v[0] for v in worst.values()), max(v[1] for v in worst.values())))
