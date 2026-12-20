"""Step 35A (offline, CPU, exploratory): what changes physically during closure when the closing rate changes?

Per engine and condition (35A traces, seed 4, 4 objects x 3 runs), contact-phase features from analyze_q31b2.per_env:
commanded vs physical finger closure 0.1 / 0.3 s after first contact, tracking error, object slide and tilt from contact
to lift, contact-to-lift time, tipping before lift, lift rate. Medians over episodes with contact. Not registered.

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q35a_mech.py [--out output/vla/q35/report_a/mech.md]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze_q31b2 as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "output/vla/q35/report_a/mech.md"))
ap.add_argument("--adir", default=str(ROOT / "output/vla/q35/a"))
args = ap.parse_args()
E = Path(args.adir)
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
CONDS = ["c07", "base", "c13", "o07", "o13"]
MED = ["cmd_close_0.1", "phys_close_0.1", "track_err_0.1", "cmd_close_0.3", "phys_close_0.3", "track_err_0.3",
       "slide_cm", "tilt_c2l_deg", "c2l_s", "pinch_h_frac", "lat_off_cm"]
FRAC = ["lifted", "tip_pre_lift", "first_thumb"]


def main():
  L = ["# Step 35A: contact-phase features by closing rate (exploratory, not registered)", "",
       "Medians over episodes with a hand-object contact (4 objects x 3 runs x 128 layouts per cell); closure in rad (norm "
       "over the 7 hand joints, relative to the open hand at t = 0); c2l_s = first contact to 3 cm lift.", ""]
  for e in ("mj", "is"):
    L += [f"## {'MuJoCo' if e == 'mj' else 'Isaac'}", "", "| feature | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    R = {}
    for c in CONDS:
      rows = []
      for obj in OBJS:
        for r in (1, 2, 3):
          d = A.load(str(E / f"{e}_{c}_{obj}_s4_r{r}_trace.npz"), e)
          for x in A.per_env(d):
            if x["contacted"]:
              x["c2l_s"] = (x["t_rise"] - x["t_contact"]) if x["t_rise"] is not None else None
              x["first_thumb"] = "thumb" in x.get("first_group", "")
              rows.append(x)
      R[c] = rows
    for f in MED:
      cells = []
      for c in CONDS:
        v = [x[f] for x in R[c] if x.get(f) is not None]
        cells.append(f"{np.median(v):.3f}" if v else "n/a")
      L.append(f"| {f} | " + " | ".join(cells) + " |")
    for f in FRAC:
      L.append(f"| {f} (%) | " + " | ".join(f"{100 * np.mean([bool(x.get(f)) for x in R[c]]):.1f}" for c in CONDS) + " |")
    L.append(f"| contacted episodes | " + " | ".join(str(len(R[c])) for c in CONDS) + " |")
    L.append("")
  Path(args.out).write_text("\n".join(L) + "\n")
  print("\n".join(L))


if __name__ == "__main__":
  main()
