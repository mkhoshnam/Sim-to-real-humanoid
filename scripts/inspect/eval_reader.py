"""Goal A: read the gauge, then compare one look, three looks from the same pose, and a second viewpoint.

  uv run python scripts/inspect/eval_reader.py --split dev  --n 200
  uv run python scripts/inspect/eval_reader.py --split test --n 600

The controller sees only the reader's output on camera frames, its own waist angles (encoder noise) and IMU gravity
(noise). It starts facing straight ahead and leans back until a dial is found. Truth is used afterwards to score, and on
the world side to build the scene (lamp placement).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
os.environ["OMP_NUM_THREADS"] = "1"
from g1pp.video import use_cpu_gl  # noqa: E402

use_cpu_gl()

import numpy as np  # noqa: E402

LEANS = (0.0, 10.0, 20.0, 29.0)  # deg back
YAW = 12.0  # deg, waist turn of the second view
ROLL = 15.0  # deg, sideways lean of the waist (moves the camera about 10 cm)
TOL = 0.02  # a reading is wrong if it is off by more than 2 % of full scale
SEEDS = {"dev": 2000, "test": 30000, "test2": 31000}


def waist_of(lean, yaw=0.0, roll=0.0):
  return (np.radians(yaw), np.radians(roll), -min(np.radians(lean), 0.52))


def in_view(S, sc, pos, R):
  c, right, up, _ = S.frame_of(sc)
  a = np.linspace(0, 2 * np.pi, 24)
  p = (c + sc["radius"] * (np.cos(a)[:, None] * right + np.sin(a)[:, None] * up) - pos) @ R
  u, v = S.W / 2 + S.F * p[:, 0] / -p[:, 2], S.H / 2 - S.F * p[:, 1] / -p[:, 2]
  return bool((p[:, 2] < 0).all() and u.min() > 0 and u.max() < S.W and v.min() > 0 and v.max() < S.H)


def run_scene(seed: int) -> dict:
  import mujoco
  import scene as S
  import torch

  from g1pp import gauge as G

  torch.set_num_threads(1)
  rob = run_scene.rob = getattr(run_scene, "rob", None) or S.Robot()
  sc = S.sample_scene(np.random.default_rng(seed))
  rng = np.random.default_rng(seed + 1)
  pan = S.Panel(sc)
  visible = [l for l in LEANS if in_view(S, sc, *rob.camera(waist_of(l), sc["tilt"])[:2])]
  pan.lamp_position(rob.camera(waist_of(visible[0] if visible else 0.0), sc["tilt"])[0])
  ren = mujoco.Renderer(pan.m, S.H, S.W)
  bias = rng.uniform(-0.015, 0.015, 3)
  fs = sc["spec"].vmax - sc["spec"].vmin

  def look(lean, yaw=0.0, roll=0.0):
    waist = waist_of(lean, yaw, roll)
    pos, R, Rp = rob.camera(waist, sc["tilt"])
    rgb, depth = pan.render(ren, pos, R, rng)
    grav = Rp.T @ np.array([0, 0, -1.0]) + rng.normal(0, 0.008, 3)
    up = G.camera_up(np.asarray(waist) + bias + rng.uniform(-0.01, 0.01, 3), grav / np.linalg.norm(grav))
    r = G.read_gauge(rgb, depth, S.INTR, up, sc["spec"])
    if r is None:
      return None
    r.pop("centre")
    r["err"] = (r["value"] - sc["value"]) / fs
    r["lean"], r["yaw"], r["roll"] = lean, yaw, roll
    return r

  # search: upright first, lean back until a dial is found
  first, lean, searched = None, None, 0
  for lean in LEANS:
    searched += 1
    first = look(lean)
    if first is not None:
      break
  rec = {"seed": seed, "visible": bool(visible), "glare": sc["glare"], "searched": searched, "first": first,
         "repeat": [], "second": [], "side": []}
  if first is not None:
    rec["repeat"] = [look(lean), look(lean)]
    other = lean + 10 if lean + 10 <= 29 else lean - 9
    rec["second"] = [look(other), look(lean, YAW), look(lean, -YAW)]
    s = 1.0 if first["glare_right"] >= 0 else -1.0  # positive waist roll moves the camera to the robot's right
    rec["side"] = [look(lean, roll=s * ROLL), look(lean, roll=-s * ROLL), look(other)]
  ren.close()
  return rec


METHODS = ("one look", "three looks, same pose", "second viewpoint", "sideways lean")


def decide(rec, G):
  """{method: (accepted error or None, frames used)}. Uses only reader outputs."""
  f, n0 = rec["first"], rec["searched"]
  if f is None:
    return {k: (None, n0) for k in METHODS}
  out = {"one look": (f["err"] if G.accept(f) else None, n0)}
  ok = [r for r in [f, *rec["repeat"]] if G.accept(r)]
  agree = len(ok) >= 2 and np.ptp([r["err"] for r in ok]) <= 0.02  # err differs from value by a constant and a scale
  out["three looks, same pose"] = (float(np.median([r["err"] for r in ok])) if agree else None, n0 + 2)
  for name, key in (("second viewpoint", "second"), ("sideways lean", "side")):
    err, used = out["one look"][0], n0
    if err is None:
      for r in rec[key]:
        used += 1
        if G.accept(r):
          err = r["err"]
          break
    out[name] = (err, used)
  return out


def summarise(recs, G):
  L = []
  groups = (("all scenes", recs), ("no glare", [r for r in recs if not r["glare"]]),
            ("lamp reflection near the dial", [r for r in recs if r["glare"]]))
  res = {}
  for name, rs in groups:
    L += ["", f"**{name}** ({len(rs)})", "", "| method | gives a reading % | wrong among readings % | "
          "wrong readings, % of scenes | frames per scene |", "|---|---|---|---|---|"]
    for k in METHODS:
      d = [decide(r, G)[k] for r in rs]
      acc = [e for e, _ in d if e is not None]
      wrong = sum(abs(e) > TOL for e in acc)
      x = {"coverage": 100 * len(acc) / len(rs), "wrong_of_accepted": 100 * wrong / max(len(acc), 1),
           "wrong_of_scenes": 100 * wrong / len(rs), "frames": float(np.mean([u for _, u in d])),
           "median_abs_err": 100 * float(np.median(np.abs(acc))) if acc else None}
      res[f"{name}/{k}"] = x
      L.append(f"| {k} | {x['coverage']:.1f} | {x['wrong_of_accepted']:.1f} | {x['wrong_of_scenes']:.1f} | "
               f"{x['frames']:.1f} |")
  return L, res


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--split", default="dev", choices=list(SEEDS))
  ap.add_argument("--n", type=int, default=200)
  ap.add_argument("--workers", type=int, default=8)
  a = ap.parse_args()
  seeds = [SEEDS[a.split] + i for i in range(a.n)]
  with mp.get_context("spawn").Pool(a.workers) as pool:
    recs = pool.map(run_scene, seeds, chunksize=1)
  out = ROOT / "output/inspect"
  out.mkdir(parents=True, exist_ok=True)
  (out / f"reader_{a.split}.json").write_text(json.dumps(recs))
  from g1pp import gauge

  L, res = summarise(recs, gauge)
  vis = [r for r in recs if r["visible"]]
  head = [f"# Gauge reader, {a.split} scenes (seeds {seeds[0]}-{seeds[-1]})", "",
          f"A reading is wrong if it is off by more than {100 * TOL:.0f} % of full scale.",
          f"Gauge geometrically visible in some lean: {100 * len(vis) / len(recs):.1f} % of scenes; "
          f"a dial found: {100 * np.mean([r['first'] is not None for r in recs]):.1f} %."]
  (out / f"reader_{a.split}.md").write_text("\n".join(head + L) + "\n")
  (out / f"reader_{a.split}_summary.json").write_text(json.dumps(res, indent=1))
  print("\n".join(head + L))


if __name__ == "__main__":
  main()
