"""Training pictures for the learned gauge reader: random gauges (value, style, size, light, viewpoint), rendered,
given camera errors, and then found and flattened by the same camera-only code the robot runs (``g1pp.gauge_net``).

The only thing taken from the scene description is the answer: the gauge's value (user approved, 24 Dec), and the scale
angles the operator would enter.

  uv run python scripts/inspect/gauge_data.py --first 100000 --scenes 12000 --workers 24
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
os.environ["OMP_NUM_THREADS"] = "1"
from g1pp.video import use_cpu_gl  # noqa: E402

use_cpu_gl()

import numpy as np  # noqa: E402

# step 57: with GAUGE_FINDER=1 (--finder) the learned finder places the dial and the pictures go to output/finder/needle
FINDER = os.environ.get("GAUGE_FINDER") == "1"
OUT = ROOT / ("output/finder/needle" if FINDER else "output/inspect/gauge_net")
VIEWS_PER_SCENE = 4


def make(seed: int):
  """[(crop, fraction of the scale, start_deg, sweep_deg, seed)] of one scene."""
  import torch

  import eval_views as E
  import render_mujoco as RM
  import scene as S
  import world as W

  from g1pp import gauge_net as GN

  torch.set_num_threads(1)
  make.rob = getattr(make, "rob", None) or S.Robot()
  tmp = Path(tempfile.mkdtemp(prefix=f"than_g{seed}_"))
  out = []
  try:
    W.write_job(make.rob, seed, True, tmp)
    job = json.loads((tmp / "scene.json").read_text())
    rng = np.random.default_rng(seed + 101)
    seen = [n for n, v in job["views"].items() if W.in_view(job["scene"], v)]
    if not seen:
      return []
    names = [str(n) for n in rng.choice(seen, size=min(VIEWS_PER_SCENE, len(seen)), replace=False)]
    job["views"] = {n: job["views"][n] for n in names}
    (tmp / "scene.json").write_text(json.dumps(job))
    RM.render_job((tmp, tmp / "r"))
    sc = job["scene"]
    vmin, vmax, start, sweep = sc["spec"]
    frac = (sc["value"] - vmin) / (vmax - vmin)  # the answer (training label)
    spec = GN.GaugeSpec(vmin, vmax, start, sweep)
    for name in names:
      v = job["views"][name]
      rgb, depth, noise = E.load(tmp / "r", job, name)
      grav = np.array(v["pelvis_R"]).T @ np.array([0, 0, -1.0]) + noise.normal(0, 0.008, 3)
      up = GN.camera_up(np.asarray(v["waist"]) + noise.uniform(-0.02, 0.02, 3), grav / np.linalg.norm(grav))
      if FINDER:
        from g1pp import gauge_found as GF

        found = GF.find_dial(rgb, depth, E.INTR)
        r = None if found is None else {"centre": found[0], "radius_m": found[1]}
      else:
        r = GN.G3.read_gauge(rgb, depth, E.INTR, up, spec)
      if r is None:
        continue
      crop = GN.dial_crop(rgb, depth, E.INTR, up, r["centre"], r["radius_m"])
      if crop is not None:
        out.append((crop, frac, start, sweep, seed))
  finally:
    shutil.rmtree(tmp, ignore_errors=True)
  return out


def save(rows, path: Path):
  crops, frac, start, sweep, seed = zip(*rows)
  np.savez(path, crop=np.stack(crops), frac=np.array(frac, np.float32), start=np.array(start, np.float32),
           sweep=np.array(sweep, np.float32), seed=np.array(seed))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--first", type=int, default=100000)
  ap.add_argument("--scenes", type=int, default=12000)
  ap.add_argument("--workers", type=int, default=24)
  ap.add_argument("--finder", action="store_true", help="place the dial with the learned finder (step 57)")
  a = ap.parse_args()
  if a.finder and not FINDER:
    os.environ["GAUGE_FINDER"] = "1"
    os.execv(sys.executable, [sys.executable, *sys.argv])  # so that OUT and the workers see it
  OUT.mkdir(parents=True, exist_ok=True)
  rows, part, total = [], 0, 0
  with mp.get_context("spawn").Pool(a.workers) as pool:
    for i, got in enumerate(pool.imap_unordered(make, range(a.first, a.first + a.scenes), chunksize=2)):
      rows += got
      if len(rows) >= 4000 or (i == a.scenes - 1 and rows):
        save(rows, OUT / f"data_{a.first}_{part:02d}.npz")
        total, part, rows = total + len(rows), part + 1, []
      if i % 500 == 499:
        print(f"{i + 1} of {a.scenes} scenes, {total + len(rows)} pictures", flush=True)
  print("pictures", total)


if __name__ == "__main__":
  main()
