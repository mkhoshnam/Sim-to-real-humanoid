"""Step 35B: open-loop action sequence from a recorded trace (offline, CPU).

The observation recorded before the policy call at step t+1 holds the raw action applied at step t (obs[40:50] =
last_action, no noise). act[t] = obs[t+1, :, 40:50] for t <= te-2, where te is the raw alive length of the episode (the
action of the last alive step is never observed); later steps repeat the last observed action.
Only the policy's own outputs are used: no simulator state enters the replayed commands.

Usage: .venv/bin/python -B scripts/vla/q24/make_replay_q35b.py <trace.npz> <out.npz>
"""
import sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
d = np.load(src)
obs, al = d["obs"], d["alive"].astype(bool)
T, N = al.shape
act = np.zeros((T, N, 10), np.float32)
act[: T - 1] = obs[1:, :, 40:50]
te = al.sum(0)
for e in range(N):
  last = max(int(te[e]) - 2, 0)
  act[last + 1:, e] = act[last, e]
np.savez_compressed(dst, act=act, te=te, src=np.array(src))
print(f"{dst}: T={T} N={N} alive steps median {int(np.median(te))} min {int(te.min())}; grip range "
      f"[{act[..., 9].min():.2f}, {act[..., 9].max():.2f}]")
