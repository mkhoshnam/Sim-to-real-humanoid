"""Step 35C: add a per-env switch step to a 35B replay file (offline, CPU).

A grasp attempt is a run of closing grip commands (raw act[t, 9] > 0) lasting >= MIN_ON steps; shorter runs are the
policy's brief blips before contact (run lengths are bimodal: 2-5 vs >= 10 steps). until[e] = the step at which the
first attempt ends (first non-closing command after it). Before it, both engines apply the same recorded commands; from
it on, the policy decides (retry or continue). Episodes whose first attempt never ends keep the full replay (until = T).
Mode "onset": until[e] = the step at which the first attempt starts instead (shared approach, the policy grasps);
episodes without an attempt keep the full replay.
Only the policy's own recorded outputs are used.

Usage: .venv/bin/python -B scripts/vla/q24/make_replay_q35c.py <35B replay.npz> <out.npz> [end|onset]
"""
import sys

import numpy as np

MIN_ON = 10
src, dst = sys.argv[1], sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else "end"
assert MODE in ("end", "onset")
d = np.load(src)
act, te = d["act"], d["te"]
T, N, _ = act.shape
s = act[..., 9] > 0
until = np.full(N, T, np.int64)
for e in range(N):
  n = max(int(te[e]) - 1, 0)                              # recorded part of the episode
  on = next((t for t in range(n - MIN_ON + 1) if s[t:t + MIN_ON, e].all() and (t == 0 or not s[t - 1, e])), None)
  if on is None:
    continue
  if MODE == "onset":
    until[e] = on
    continue
  off = next((t for t in range(on + MIN_ON, n) if not s[t, e]), None)
  if off is not None:
    until[e] = off
np.savez_compressed(dst, act=act, te=te, until=until, src=d["src"], mode=np.array(MODE))
sw = until < T
print(f"{dst} ({MODE}): switch in {sw.mean():.0%} of envs, median {np.median(until[sw]) * 0.02:.2f} s "
      f"[p10 {np.percentile(until[sw], 10) * 0.02:.2f}, p90 {np.percentile(until[sw], 90) * 0.02:.2f}]")
