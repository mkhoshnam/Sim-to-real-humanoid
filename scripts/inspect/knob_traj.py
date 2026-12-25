"""Read the recorded switch attempts (knob_round.py): what was refused, and where the true hand was in each phase.

  uv run python scripts/inspect/knob_traj.py output/inspect/knob/traj/<name>/*.npz

Offline diagnosis only: uses the simulator's truth stored with each attempt.
"""

import sys

import numpy as np

for path in sys.argv[1:]:
  z = np.load(path)
  print(f"== {path}")
  rej = z["rejected"]
  if len(rej):
    t, out, phi, e, r, dq = rej.reshape(-1, 6).T
    why = {"position": int((e >= 0.012).sum()), "rotation": int((r >= 0.15).sum()), "jump": int((dq >= 0.15).sum())}
    print(f"   refused {len(t)}: {why}; median ik err {100 * np.median(e):.1f} cm, rot {np.median(r):.2f} rad, step {np.median(dq):.2f} rad")
  phase = z["phase"]
  ends = [i for i in range(len(phase)) if i == len(phase) - 1 or phase[i + 1] != phase[i]]
  for i in ends:
    miss = 100 * (z["true_hand"][i] - np.array((0.0, z["out"][i], 0.0)))
    print(f"   {z['t'][i]:6.1f} {phase[i]:10s} out {100 * z['out'][i]:4.1f} true miss (right, out, up) {np.round(miss, 1).tolist()}"
          f"  joint lag {np.abs(z['q_cmd'][i] - z['q_meas'][i]).max():.2f} lever {z['lever'][i]:+.0f}")
