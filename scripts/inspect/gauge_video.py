"""Video of the gauge reader at work: the head-camera frames it gets, what it reads in each, and what it reports.

  uv run python scripts/inspect/gauge_video.py --backend isaac --split htest2 --n 12
  uv run python scripts/inspect/gauge_video.py --backend isaac --split htest2 --reader gauge_net --mix

Scenes are the first ``n`` of the split (not selected). With ``--mix`` they are picked from the evaluation results so
that the failures are shown: every wrong reading (up to 6), up to 4 "not sure", then correct ones up to ``n``. The reader rule is "two views agree": a value is reported only
if two different viewpoints give it, otherwise "not sure". The true value is drawn for the viewer only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import importlib  # noqa: E402

import imageio  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import eval_views as E  # noqa: E402

FPS = 10


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--backend", required=True, choices=["mujoco", "isaac"])
  ap.add_argument("--split", default="htest2")
  ap.add_argument("--n", type=int, default=12)
  ap.add_argument("--out", default=None)
  ap.add_argument("--reader", default="gauge3")
  ap.add_argument("--mix", action="store_true")
  a = ap.parse_args()
  G = importlib.import_module(f"g1pp.{a.reader}")
  seeds = sorted(int(p.name) for p in (E.BASE / "jobs" / a.split).iterdir())
  if a.mix:
    recs = json.loads((ROOT / f"output/inspect/results/{a.reader}_{a.backend}_{a.split}.json").read_text())
    err = {r["seed"]: E.decide(r)["two views agree"][0] for r in recs}
    wrong = [s for s in seeds if err[s] is not None and abs(err[s]) > E.TOL][:6]
    unsure = [s for s in seeds if err[s] is None][:4]
    right = [s for s in seeds if err[s] is not None and abs(err[s]) <= E.TOL]
    seeds = right[: max(a.n - len(wrong) - len(unsure), 0)] + unsure + wrong
  else:
    seeds = seeds[: a.n]
  frames, tally = [], {"read": 0, "wrong": 0, "not sure": 0}
  for number, seed in enumerate(seeds, start=1):
    job = json.loads((E.BASE / "jobs" / a.split / str(seed) / "scene.json").read_text())
    folder = E.BASE / a.backend / a.split / str(seed)
    sc = job["scene"]
    vmin, vmax, start, sweep = sc["spec"]
    spec = G.GaugeSpec(vmin, vmax, start, sweep)
    bias = np.random.default_rng(seed + 3).uniform(-0.015, 0.015, 3)

    def look(view):
      v = job["views"][view]
      rgb, depth, rng = E.load(folder, job, view)
      grav = np.array(v["pelvis_R"]).T @ np.array([0, 0, -1.0]) + rng.normal(0, 0.008, 3)
      up = G.camera_up(np.asarray(v["waist"]) + bias + rng.uniform(-0.01, 0.01, 3), grav / np.linalg.norm(grav))
      return rgb, G.read_gauge(rgb, depth, E.INTR, up, spec)

    def show(rgb, r, lines, colour, seconds):
      img = Image.fromarray(rgb).resize((960, 540))
      canvas = Image.new("RGB", (1280, 540), (20, 20, 20))
      canvas.paste(img, (0, 0))
      draw = ImageDraw.Draw(canvas)
      if r is not None:
        c = r["centre"]
        u, w = E.INTR[0] * c[0] / c[2] + E.INTR[2], E.INTR[1] * c[1] / c[2] + E.INTR[3]
        half = E.INTR[0] * 0.085 / c[2]
        crop = Image.fromarray(rgb).crop((int(u - half), int(w - half), int(u + half), int(w + half)))
        canvas.paste(crop.resize((300, 300), Image.LANCZOS), (970, 10))
        s = 0.75
        draw.ellipse((u * s - half * s, w * s - half * s, u * s + half * s, w * s + half * s), outline=(255, 210, 0),
                     width=2)
      draw.text((970, 320), f"scene {number} of {len(seeds)}  ({a.backend})", fill=(160, 160, 160), font_size=18)
      y = 352
      for text in lines:
        draw.text((970, y), text, fill=colour if text == lines[-1] else (230, 230, 230), font_size=20)
        y += 28
      frames.extend([np.asarray(canvas)] * int(seconds * FPS))

    first, lean = None, None
    for lean in E.LEANS:
      rgb, first = look(f"{lean}_mid")
      if first is not None:
        break
      show(rgb, None, ["no gauge in view:", f"lean back further ({lean} deg)"], (255, 160, 60), 0.6)
    got, value, views, lines = [], None, 0, []
    if first is not None:
      side = ("rollp", "rolln") if first.get("glare_right", 0.0) >= 0 else ("rolln", "rollp")
      i = E.LEANS.index(lean)
      other = E.LEANS[i + 1] if i + 1 < len(E.LEANS) else E.LEANS[i - 1]
      for view in (f"{lean}_mid", f"{lean}_{side[0]}", f"{lean}_{side[1]}", f"{other}_mid", f"{lean}_yawp", f"{lean}_yawn"):
        rgb, r = look(view)
        views += 1
        ok = r is not None and G.accept(r)
        lines = [*lines, f"view {views}: " + (f"{r['value']:.4g}" if ok else "not usable")][-4:]
        if ok:
          match = [v for v in got if abs(v - r["value"]) <= 0.015 * (vmax - vmin)]
          if match:
            value = 0.5 * (match[0] + r["value"])
          got.append(r["value"])
        show(rgb, r, lines, (230, 230, 230), 0.9)
        if value is not None:
          break
    truth = sc["value"]
    if value is None:
      tally["not sure"] += 1
      verdict, colour = "NOT SURE", (255, 160, 60)
    else:
      wrong = abs(value - truth) / (vmax - vmin) > E.TOL
      tally["read"] += 1
      tally["wrong"] += wrong
      verdict, colour = f"READ {value:.4g}", (255, 70, 70) if wrong else (80, 220, 90)
    show(rgb, r if first is not None else None, [f"true value: {truth:.4g}", f"scale {vmin:g} to {vmax:g}", verdict],
         colour, 1.8)
  name = f"gauge_reading_{a.backend}" if a.reader == "gauge3" else f"learned_{a.reader}_{a.backend}"
  out = ROOT / (a.out or f"output/video/gauge_reading/{name}.mp4")
  out.parent.mkdir(parents=True, exist_ok=True)
  imageio.mimsave(out, frames, fps=FPS, macro_block_size=1)
  print(f"video {out}: {len(seeds)} scenes, {tally}")


if __name__ == "__main__":
  main()
