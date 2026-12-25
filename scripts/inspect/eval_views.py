"""Goal A: run a gauge reader on rendered frames (MuJoCo or Isaac) with the look-again logic of ``eval_reader.py``.

  uv run python scripts/inspect/eval_views.py --backend mujoco --split hdev --reader gauge

The controller sees only the reader's output on camera frames, its own waist angles (encoder noise) and IMU gravity
(noise). Sensor effects (exposure gain, blur, pixel noise, depth noise) are applied here, the same way for both
renderers. Truth is used only to score.
"""

from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

BASE = ROOT / "output/inspect/render"
LEANS = (0, 10, 20, 29)
TOL = 0.02
F = 360.0 / np.tan(np.radians(21.0))
INTR = (F, F, 640.0, 360.0)
METHODS = ("one look", "three looks, same pose", "second viewpoint", "sideways lean", "lean, then turn",
           "two views agree")


def load(folder: Path, job: dict, view: str, rep: int = 0):
  """Sensor frame of one view: the raw render plus the scene's exposure, blur, noise and depth noise."""
  sc = job["scene"]
  rgb = np.asarray(Image.open(folder / f"{view}.png"), np.float32)[..., :3]
  depth = np.asarray(Image.open(folder / f"{view}_d.png"), np.float32) / 1000.0
  rng = np.random.default_rng([sc["seed"], list(job["views"]).index(view), rep])
  # a reflection that clipped the render is far brighter than the face: exposure does not bring it back down
  rgb = np.where(rgb >= 254, 255.0, rgb * sc["gain"])
  if sc["blur"] > 0.2:
    rgb = ndimage.gaussian_filter(rgb, (sc["blur"], sc["blur"], 0))
  rgb += rng.normal(0, sc["noise"], rgb.shape)
  depth = depth + rng.normal(0, 1, depth.shape).astype(np.float32) * 0.0015 * depth**2
  return np.clip(rgb, 0, 255).astype(np.uint8), depth.astype(np.float32), rng


def run_scene(args) -> dict:
  seed, backend, split, reader, sets = args
  import torch

  torch.set_num_threads(1)
  G = importlib.import_module(f"g1pp.{reader}")
  for k, v in sets:  # development only: try reader constants without editing the file
    assert hasattr(G, k), k
    setattr(G, k, v)
  job = json.loads((BASE / "jobs" / split / str(seed) / "scene.json").read_text())
  folder = BASE / backend / split / str(seed)
  sc = job["scene"]
  vmin, vmax, start, sweep = sc["spec"]
  spec = G.GaugeSpec(vmin, vmax, start, sweep)
  bias = np.random.default_rng(seed + 3).uniform(-0.015, 0.015, 3)

  def look(lean, mod="mid", rep=0):
    view = f"{lean}_{mod}"
    v = job["views"][view]
    rgb, depth, rng = load(folder, job, view, rep)
    grav = np.array(v["pelvis_R"]).T @ np.array([0, 0, -1.0]) + rng.normal(0, 0.008, 3)
    up = G.camera_up(np.asarray(v["waist"]) + bias + rng.uniform(-0.01, 0.01, 3), grav / np.linalg.norm(grav))
    r = G.read_gauge(rgb, depth, INTR, up, spec)
    if r is None:
      return None
    r.pop("centre", None)
    r["err"] = (r["value"] - sc["value"]) / (vmax - vmin)
    r["view"], r["ok"] = view, bool(G.accept(r))
    return r

  first, lean, searched = None, None, 0
  for lean in LEANS:
    searched += 1
    first = look(lean)
    if first is not None:
      break
  st = sc["style"] or {}
  rec = {"seed": seed, "visible": job["visible"], "glare": sc["glare"], "dark": st.get("dark", False),
         "bezel": st.get("bezel", "black"), "shape": st.get("shape", "bar"), "searched": searched, "first": first,
         "repeat": [], "second": [], "side": []}
  if first is not None:
    rec["repeat"] = [look(lean, rep=1), look(lean, rep=2)]
    i = LEANS.index(lean)
    other = LEANS[i + 1] if i + 1 < len(LEANS) else LEANS[i - 1]
    rec["second"] = [look(other), look(lean, "yawp"), look(lean, "yawn")]
    a, b = ("rollp", "rolln") if first.get("glare_right", 0.0) >= 0 else ("rolln", "rollp")
    rec["side"] = [look(lean, a), look(lean, b), look(other)]
  return rec


def decide(rec):
  """{method: (accepted error or None, frames used)}. Uses only reader outputs."""
  f, n0 = rec["first"], rec["searched"]
  if f is None:
    return {k: (None, n0) for k in METHODS}
  ok1 = lambda r: r is not None and r["ok"]  # noqa: E731
  out = {"one look": (f["err"] if f["ok"] else None, n0)}
  ok = [r for r in [f, *rec["repeat"]] if ok1(r)]
  agree = len(ok) >= 2 and np.ptp([r["err"] for r in ok]) <= 0.02  # err is value up to a constant and a scale
  out["three looks, same pose"] = (float(np.median([r["err"] for r in ok])) if agree else None, n0 + 2)
  for name, key in (("second viewpoint", "second"), ("sideways lean", "side")):
    err, used = out["one look"][0], n0
    if err is None:
      for r in rec[key]:
        used += 1
        if ok1(r):
          err = r["err"]
          break
    out[name] = (err, used)
  # the sideways lean, and if still nothing the two waist turns
  err, used = out["sideways lean"]
  if err is None:
    for r in rec["second"][1:]:
      used += 1
      if ok1(r):
        err = r["err"]
        break
  out["lean, then turn"] = (err, used)
  # cautious mode: report only a value that two different viewpoints give (within 1.5 % of full scale)
  got, err, used = [], None, n0
  if f["ok"]:
    got.append(f["err"])
  for r in [*rec["side"], *rec["second"][1:]]:
    used += 1
    if ok1(r):
      match = [e for e in got if abs(e - r["err"]) <= 0.015]
      if match:
        err = 0.5 * (match[0] + r["err"])
        break
      got.append(r["err"])
  out["two views agree"] = (err, used)
  return out


def table(recs, fn, methods):
  L, res = [], {}
  groups = [("all scenes", lambda r: True), ("no lamp reflection", lambda r: not r["glare"]),
            ("lamp reflection near the dial", lambda r: r["glare"]), ("light face", lambda r: not r["dark"]),
            ("dark face", lambda r: r["dark"]), ("chrome bezel", lambda r: r["bezel"] == "chrome"),
            ("needle with tail", lambda r: r["shape"] == "tail")]
  for name, sel in groups:
    rs = [r for r in recs if sel(r)]
    if not rs:
      continue
    L += ["", f"**{name}** ({len(rs)})", "", "| method | gives a reading % | wrong among readings % | "
          "wrong readings, % of scenes | frames per scene |", "|---|---|---|---|---|"]
    for k in methods:
      d = [fn(r)[k] for r in rs]
      acc = [e for e, _ in d if e is not None]
      wrong = sum(abs(e) > TOL for e in acc)
      x = {"n": len(rs), "readings": len(acc), "wrong": wrong, "coverage": 100 * len(acc) / len(rs),
           "wrong_of_accepted": 100 * wrong / max(len(acc), 1), "frames": float(np.mean([u for _, u in d])),
           "median_abs_err": 100 * float(np.median(np.abs(acc))) if acc else None}
      res[f"{name}/{k}"] = x
      L.append(f"| {k} | {x['coverage']:.1f} | {x['wrong_of_accepted']:.1f} | {100 * wrong / len(rs):.1f} | "
               f"{x['frames']:.1f} |")
  return L, res


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--backend", required=True, choices=["mujoco", "isaac"])
  ap.add_argument("--split", required=True)
  ap.add_argument("--reader", default="gauge")
  ap.add_argument("--workers", type=int, default=32)
  ap.add_argument("--n", type=int, default=0)
  ap.add_argument("--set", default="", help="NAME=value,... reader constants (development only)")
  a = ap.parse_args()
  seeds = sorted(int(p.name) for p in (BASE / "jobs" / a.split).iterdir())
  if a.n:
    seeds = seeds[: a.n]
  sets = [(k, type(json.loads(v))(json.loads(v))) for k, v in (x.split("=") for x in a.set.split(",") if x)]
  with mp.get_context("spawn").Pool(a.workers) as pool:
    recs = pool.map(run_scene, [(s, a.backend, a.split, a.reader, sets) for s in seeds], chunksize=1)
  out = ROOT / "output/inspect/results"
  out.mkdir(parents=True, exist_ok=True)
  name = f"{a.reader}_{a.backend}_{a.split}" + (f"_{a.set}" if a.set else "")
  (out / f"{name}.json").write_text(json.dumps(recs))
  L, res = table(recs, decide, METHODS)
  head = [f"# {a.reader} on {a.backend} frames, {a.split} (seeds {seeds[0]}-{seeds[-1]})", "",
          f"A reading is wrong if it is off by more than {100 * TOL:.0f} % of full scale.",
          f"Gauge geometrically visible in some lean: {100 * np.mean([r['visible'] for r in recs]):.1f} % of scenes; "
          f"a dial found: {100 * np.mean([r['first'] is not None for r in recs]):.1f} %."]
  (out / f"{name}.md").write_text("\n".join(head + L) + "\n")
  (out / f"{name}_summary.json").write_text(json.dumps(res, indent=1))
  cut = L.index(next((x for x in L if x.startswith("**no lamp")), L[-1])) if len(L) > 8 else len(L)
  print("\n".join(head + L[:cut]))
  for g in sorted({k.split("/")[0] for k in res}):
    x = res[f"{g}/sideways lean"]
    print(f"  {g}: {x['coverage']:.1f}% read, {x['wrong']} wrong of {x['readings']}")


if __name__ == "__main__":
  main()
