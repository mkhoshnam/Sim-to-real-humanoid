"""Compare robot physical parameters: MuJoCo training model vs. Isaac (output/isaac/props_isaac.json)."""

import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
I = json.loads((ROOT / "output/isaac/props_isaac.json").read_text())
m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/g1_dex3/g1_dex3.xml"))
print(f"total mass: MuJoCo {m.body_mass.sum():.3f}  Isaac {I['total_mass']:.3f}")
bad = []
for b, mi in I["masses"].items():
  mm = m.body_mass[m.body(b).id]
  if abs(mm - mi) > 1e-3 * max(1, mm):
    bad.append((b, mm, mi))
print("mass mismatches:", bad[:10])
print(f"{'joint':30s} {'MJ range':>18s} {'Isaac range':>18s} {'vel_lim':>9s} {'stiff':>7s} {'damp':>6s} {'arm':>7s} {'fric':>6s}")
for n, p in I["joints"].items():
  j = m.joint(n)
  r = m.jnt_range[j.id]
  if "right" in n or "waist" in n:
    print(f"{n:30s} {str(np.round(r, 3)):>18s} {str(np.round(p['limits'], 3)):>18s} {p['vel_limit']:9.2f} "
          f"{p['stiffness']:7.1f} {p['damping']:6.2f} {p['armature']:7.4f} {str(p['friction']):>6s}")
