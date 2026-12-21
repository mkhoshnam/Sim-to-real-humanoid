"""Step 39 function pilot (base only, seed 90): apply the protocol's inclusion rule to v15 4799 and v13 4400.
Rule (output/vla/q39/protocol.md §2): all 8 traces present with a valid command line, pooled base stable finish >= 15% in
each engine. Also reported (descriptive): per-object rates, and per-episode agreement of each ancestor with v17b on the same
layouts (a rough sign of how differently the policies behave; no repeat of v17b at seed 90 to compare with).
Usage: .venv/bin/python -B scripts/vla/q24/analyze_q39_pilot.py  ->  output/vla/q39/pilot/report.md
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
_argv = sys.argv
sys.argv = [sys.argv[0]]
import analyze_q34 as Q4  # noqa: E402
sys.argv = _argv

ROOT = Path(__file__).resolve().parents[3]
Q = ROOT / "output/vla/q39/pilot"
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
POLS = {"v17b": "2026-12-11_21-42-35_v17b_real", "v15": "2026-12-11_14-03-05_v15_bodysafe",
        "v13": "2026-12-05_18-37-18_v13"}
EXP = {"v17b": "output/deploy/v17b5400", "v15": "v15_bodysafe/export", "v13": "v13/export"}
SD = 90


def main():
  L = ["# Step 39 function pilot (base settings, seed 90, one run, 128 layouts x 4 objects)", "",
       "| policy | engine | " + " | ".join(OBJS) + " | pooled stable | traces valid |", "|---" * 8 + "|"]
  Y, incl = {}, {}
  for p in POLS:
    ok_p = True
    for e in ("mj", "is"):
      vals, ok = [], 0
      for o in OBJS:
        f = Q / f"{p}_{e}_base_{o}_s{SD}_r1_trace.npz"
        log = Q / f"{p}_{e}_base_{o}_s{SD}_r1.log"
        first = log.read_text(errors="ignore").splitlines()[:1] if log.exists() else []
        good = f.exists() and bool(first) and first[0].startswith("CMD: ") and \
          (POLS[p] in first[0] if e == "mj" else EXP[p] in first[0]) and "--speed 0.75" in first[0] and \
          "rate" not in first[0]
        if not f.exists():
          vals.append(np.full(128, np.nan))
          continue
        plate = np.load(Q / f"v17b_mj_base_{o}_s{SD}_r1_init.npz")["init_plate_pos"][:, :2]
        vals.append(Q4.outcomes(f, e, plate)[0]["stable"].astype(float))
        ok += good
      Y[(p, e)] = np.stack(vals)
      pooled = float(np.nanmean(Y[(p, e)]))
      ok_p &= ok == 4 and pooled >= 0.15
      L.append(f"| {p} | {e} | " + " | ".join(f"{100 * np.nanmean(v):.1f}" for v in vals) +
               f" | {100 * pooled:.1f} | {ok}/4 |")
    incl[p] = bool(ok_p)
  L += ["", "Inclusion (all 8 traces valid and pooled stable >= 15% in each engine): " +
        ", ".join(f"{p} {'IN' if v else 'OUT'}" for p, v in incl.items() if p != "v17b") + ".", "",
        "Per-episode outcome agreement with v17b on the same layouts (descriptive):", ""]
  for p in ("v15", "v13"):
    for e in ("mj", "is"):
      a, b = Y[(p, e)], Y[("v17b", e)]
      m = ~(np.isnan(a) | np.isnan(b))
      L.append(f"- {p} vs v17b, {e}: {100 * float((a[m] == b[m]).mean()):.1f}% agree; both stable "
               f"{100 * float(((a[m] == 1) & (b[m] == 1)).mean()):.1f}%, only {p} {100 * float(((a[m] == 1) & (b[m] == 0)).mean()):.1f}%, "
               f"only v17b {100 * float(((a[m] == 0) & (b[m] == 1)).mean()):.1f}%")
  L.append("")
  (Q / "report.md").write_text("\n".join(L) + "\n")
  print("\n".join(L))


if __name__ == "__main__":
  main()
