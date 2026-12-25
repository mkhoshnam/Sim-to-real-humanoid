"""How well does the finder place the dial, on the gauge test scenes (another scene generator than it trained on)?

  uv run python scripts/finder/dial_check.py --split htest --backend mujoco --n 200

Truth is used to score only. The old hand-written finding (``gauge3``) is scored on the same frames.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts/inspect"))
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402


def one(job):
  seed, backend, split, step = job
  import torch

  torch.set_num_threads(1)
  import eval_views as E
  import world as W

  from g1pp import gauge3 as G3
  from g1pp import gauge_found as GF

  GF.STEP = step
  info = json.loads((E.BASE / "jobs" / split / str(seed) / "scene.json").read_text())
  sc = info["scene"]
  c, _, _, _ = W.frame_of(sc)
  rows = []
  for name, v in info["views"].items():
    if not name.endswith("_mid") or not W.in_view(sc, v):
      continue
    rgb, depth, rng = E.load(E.BASE / backend / split / str(seed), info, name)
    p = (c - np.array(v["pos"])) @ np.array(v["R"])
    truth = np.array((p[0], -p[1], -p[2]))  # camera frame: x right, y down, z forward
    grav = np.array(v["pelvis_R"]).T @ np.array([0, 0, -1.0]) + rng.normal(0, 0.008, 3)
    up = G3.camera_up(np.asarray(v["waist"]) + rng.uniform(-0.015, 0.015, 3), grav / np.linalg.norm(grav))
    spec = G3.GaugeSpec(*sc["spec"])
    out = {}
    found = GF.find_dial(rgb, depth, E.INTR)
    out["finder"] = None if found is None else (found[0], found[1])
    r = G3.read_gauge(rgb, depth, E.INTR, up, spec)
    out["hand-written"] = None if r is None else (r["centre"], r["radius_m"])
    rows.append({k: None if o is None else (float(np.linalg.norm(o[0] - truth) / sc["radius"]),
                                            float(o[1] / sc["radius"] - 1)) for k, o in out.items()})
  return rows


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--split", default="htest")
  ap.add_argument("--backend", default="mujoco")
  ap.add_argument("--n", type=int, default=200)
  ap.add_argument("--workers", type=int, default=12)
  ap.add_argument("--step", type=int, default=4, help="the finder sees every step-th pixel of 1280x720")
  a = ap.parse_args()
  import eval_views as E

  seeds = sorted(int(p.name) for p in (E.BASE / "jobs" / a.split).iterdir())[: a.n]
  with mp.get_context("spawn").Pool(a.workers) as pool:
    rows = [r for rs in pool.map(one, [(s, a.backend, a.split, a.step) for s in seeds]) for r in rs]
  res = {"split": a.split, "backend": a.backend, "step": a.step, "frames": len(rows)}
  for k in ("finder", "hand-written"):
    got = np.array([r[k] for r in rows if r[k] is not None])
    ok = got[got[:, 0] < 0.5] if len(got) else got
    res[k] = {"found_within_half_radius": round(len(ok) / len(rows), 4),
              "elsewhere": round((len(got) - len(ok)) / len(rows), 4),
              "centre_error_in_radii_median_90pct": [round(float(np.quantile(ok[:, 0], q)), 4) for q in (0.5, 0.9)],
              "radius_error_median_90pct": [round(float(np.quantile(np.abs(ok[:, 1]), q)), 4) for q in (0.5, 0.9)],
              "radius_bias": round(float(np.median(ok[:, 1])), 4)}
  print(json.dumps(res, indent=2))


if __name__ == "__main__":
  main()
