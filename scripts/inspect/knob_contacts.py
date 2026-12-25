"""Offline diagnosis of a recorded switch attempt (scoring side): what of the robot touches the switch or the panel.

  uv run python scripts/inspect/knob_contacts.py output/inspect/knob/traj/<name>/<seed>_<attempt>.npz
"""

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

path = Path(sys.argv[1])
m = mujoco.MjModel.from_binary_path(str(path.parent / "physics.mjb"))
d = mujoco.MjData(m)
z = np.load(path)
p_sw_mocap = None
panel = [i for i in range(m.ngeom) if m.geom(i).name.startswith("panel/")]
# world pose of the switch at the first row: the recording has it relative to the pelvis (true_mark, heading frame)
for i in range(0, len(z["t"]), int(sys.argv[2]) if len(sys.argv) > 2 else 10):
  q = z["quat"][i]
  yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
  c, s = math.cos(yaw), math.sin(yaw)
  r = z["true_mark"][i]
  p = z["pelvis"][i] + np.array([c * r[0] - s * r[1], s * r[0] + c * r[1], r[2]])
  d.qpos[:] = z["qpos"][i]
  d.mocap_pos[0] = p + (d.qpos[:3] - z["pelvis"][i])  # env origin
  d.mocap_quat[0] = z["switch_quat"]
  mujoco.mj_forward(m, d)
  hits = {}
  for k in range(d.ncon):
    con = d.contact[k]
    g = [int(con.geom1), int(con.geom2)]
    if not (set(g) & set(panel)):
      continue
    other = g[0] if g[1] in panel else g[1]
    mine = g[1] if g[1] in panel else g[0]
    f = np.zeros(6)
    mujoco.mj_contactForce(m, d, k, f)
    key = (m.body(m.geom_bodyid[other]).name.replace("robot/", ""), m.geom(mine).name.replace("panel/", ""))
    hits[key] = max(hits.get(key, 0.0), float(f[0]))
  print(f"{z['t'][i]:5.1f} {z['phase'][i]:10s} yaw {math.degrees(yaw):6.1f}",
        " ".join(f"{a}-{b}:{v:.0f}N" for (a, b), v in hits.items()))
