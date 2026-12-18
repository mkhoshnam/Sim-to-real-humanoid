"""Phase-balanced sampling weights for a GR00T LeRobot dataset (reviewer plan, step 4 -> v7).

Each training window is labelled by the phase of its start frame, from the recorded hand commands (offline
training-data weighting only, nothing here reaches the policy):
  closure c(t) = |right_hand_cmd(t) - open pose| / per-episode max (floored at 0.3 x the dataset's 95th percentile)
  (open pose = median first command of non-DAgger episodes; the encoder hand stops on the object, so commands are used)
  t_close = first frame with c > 0.5, t_open = first frame after t_close + 10 with c < 0.5 (release)
  approach [0, t_close-10) | grasp [t_close-10, t_close+5) | transport [t_close+5, t_open-3)
  place [t_open-3, t_open+10) | post [t_open+10, end)   (25 Hz; the expert holds the object only ~0.6 s)
Weights w = target_fraction(phase) / observed_fraction(phase) per valid window (start <= len-40), capped at --cap
(times a window may be repeated relative to the rest), then renormalized to mean 1.
Writes meta/phase_weights.json {episode_index: [w per valid start frame]} used by our GR00T clone when the env var
GR00T_PHASE_WEIGHTS points at it (sharded_single_step_dataset.py; unset = stock behaviour).

  uv run --with pyarrow python phase_weights.py <dataset_dir> [--target 25 30 25 10 10] [--stats]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

PH = ["approach", "grasp", "transport", "place", "post"]
H = 40


def phases(c):
  T = len(c)
  lab = np.zeros(T, int)
  on = np.nonzero(c > 0.5)[0]
  if len(on) == 0:
    return lab  # never closed: all approach
  tc = on[0]
  off = np.nonzero(c[tc + 10:] < 0.5)[0]
  to = tc + 10 + off[0] if len(off) else T + 100
  t = np.arange(T)
  lab[t >= tc - 10] = 1
  lab[t >= tc + 5] = 2
  lab[t >= to - 3] = 3
  lab[t >= to + 10] = 4
  return lab


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("ds")
  ap.add_argument("--target", type=float, nargs=5, default=[25, 30, 25, 10, 10])
  ap.add_argument("--cap", type=float, default=5.0)
  ap.add_argument("--stats", action="store_true", help="print fractions only, write nothing")
  a = ap.parse_args()
  ds = Path(a.ds)
  eps = [json.loads(l) for l in open(ds / "meta/episodes.jsonl")]
  hands = {}
  for e in eps:
    i = e["episode_index"]
    f = ds / f"data/chunk-{i // 1000:03d}/episode_{i:06d}.parquet"
    st = np.stack(pq.read_table(f, columns=["action"]).column(0).to_numpy(zero_copy_only=False))
    hands[i] = st[:, 25:32].astype(np.float64)
  open_pose = np.median(np.stack([hands[e["episode_index"]][0] for e in eps if not e.get("dagger")]), 0)
  d = {i: np.linalg.norm(h - open_pose, axis=1) for i, h in hands.items()}
  scale = np.percentile(np.concatenate(list(d.values())), 95)
  labs, cnt = {}, np.zeros(5)
  for i, di in d.items():
    lab = phases(di / max(di.max(), 0.3 * scale))[: max(0, len(di) - H + 1)]
    labs[i] = lab
    cnt += np.bincount(lab, minlength=5)
  frac = cnt / cnt.sum()
  tgt = np.array(a.target) / sum(a.target)
  w_ph = np.where(cnt > 0, tgt / np.maximum(frac, 1e-9), 0.0)
  w_ph = np.minimum(w_ph, a.cap * w_ph[w_ph > 0].min())
  w_ph = w_ph / (w_ph * frac).sum()  # mean weight over windows = 1
  eff = w_ph * frac
  never = sum(1 for i in labs if d[i].max() < 0.5 * 0.3 * scale)
  print(f"episodes {len(eps)}  valid windows {int(cnt.sum())}  closed-scale {scale:.3f}  never-closed episodes {never}")
  for k in range(5):
    print(f"  {PH[k]:9s} observed {100 * frac[k]:5.1f}%  target {100 * tgt[k]:5.1f}%  weight {w_ph[k]:.2f}"
          f"  -> sampled {100 * eff[k]:5.1f}%")
  if a.stats:
    return
  out = {str(i): np.round(w_ph[lab], 4).tolist() for i, lab in labs.items()}
  (ds / "meta/phase_weights.json").write_text(json.dumps(out))
  print("wrote", ds / "meta/phase_weights.json")


if __name__ == "__main__":
  main()
