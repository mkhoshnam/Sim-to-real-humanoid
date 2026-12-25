"""Step 42 scoring (offline). Common stable finish, paired by start layout, seed-stratified layout bootstrap.

  uv run python scripts/vla/q42/analyze.py screen|dev|confirm
Protocol: output/vla/q42/protocol.md. Simulator state in the traces is used only here, for scoring.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/vla/q24"))
import analyze_q31b3 as B  # noqa: E402

Q = ROOT / "output/vla/q42"
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
SEEDS = {"screen": [16, 17], "dev": [16, 17], "confirm": [18, 19, 20, 21, 22, 23]}
DOMS = ["nom", "P1", "P2", "P3", "P4", "P5", "isaac"]
ARMS = ["orig", "sense", "cmd", "both", "velpred"]


def cell(dom, arm, seeds):
  """(outcome, fall) per layout, shape (seeds, objects * 128); None if any run is missing."""
  S, F = [], []
  for sd in seeds:
    s_, f_ = [], []
    for o in OBJS:
      f = Q / f"runs/{dom}_{arm}_{o}_s{sd}_trace.npz"
      init = Q / f"runs/nom_orig_{o}_s{sd}_init.npz"
      if not f.exists() or not init.exists():
        return None
      z = np.load(f)
      d = {k: z[k] for k in z.files if k != "shape"}
      sc = B.score(d, "is" if dom == "isaac" else "mj", np.load(init)["init_plate_pos"][:, :2])
      s_.append(sc["stable4"]); f_.append(sc["fall"])
    S.append(np.concatenate(s_)); F.append(np.concatenate(f_))
  return np.stack(S).astype(float), np.stack(F).astype(float)


def boot(diff, n=10000, seed=0):
  """diff: (seeds, layouts). 95 % interval, layouts resampled within each seed."""
  rng = np.random.default_rng(seed)
  m = np.zeros(n)
  for row in diff:
    m += row[rng.integers(0, len(row), (n, len(row)))].mean(1)
  m /= len(diff)
  return 100 * diff.mean(), 100 * np.quantile(m, 0.025), 100 * np.quantile(m, 0.975)


def main():
  stage = sys.argv[1]
  seeds = SEEDS[stage]
  cells = {(d, a): c for d in DOMS for a in ARMS if (c := cell(d, a, seeds)) is not None}
  L = [f"# Step 42 {stage}: stable finish, seeds {seeds}", "",
       "| domain | arm | stable % | fall % | minus original (same domain), pp | minus nominal original, pp |",
       "|---|---|---|---|---|---|"]
  res = {}
  nom = cells.get(("nom", "orig"))
  for (d, a), (s, f) in cells.items():
    r = {"stable": 100 * s.mean(), "fall": 100 * f.mean(), "n": int(s.size)}
    txt = ["", ""]
    if a != "orig" and (d, "orig") in cells:
      r["vs_orig"] = boot(s - cells[(d, "orig")][0])
      txt[0] = "{:+.1f} [{:+.1f}, {:+.1f}]".format(*r["vs_orig"])
    if nom is not None and d not in ("nom", "isaac"):
      r["vs_nominal"] = boot(s - nom[0])
      txt[1] = "{:+.1f} [{:+.1f}, {:+.1f}]".format(*r["vs_nominal"])
    res[f"{d}/{a}"] = r
    L.append(f"| {d} | {a} | {r['stable']:.1f} | {r['fall']:.1f} | {txt[0]} | {txt[1]} |")
  harmed = [d for d in DOMS if (d, "orig") in cells and d not in ("nom", "isaac") and nom is not None
            and res[f"{d}/orig"]["vs_nominal"][0] <= -8.0]
  L += ["", f"Harmed domains (original >= 8 pp below nominal): {', '.join(harmed) or 'none'}"]
  for a, b in (("both", "cmd"), ("both", "sense"), ("both", "velpred")):
    ds = [d for d in harmed if (d, a) in cells and (d, b) in cells]
    if ds:
      diff = np.concatenate([cells[(d, a)][0] - cells[(d, b)][0] for d in ds], 1)
      res[f"pooled {a}-{b}"] = boot(diff)
      L.append("Pooled over harmed domains, {} - {}: {:+.1f} [{:+.1f}, {:+.1f}] pp".format(a, b, *res[f"pooled {a}-{b}"]))
  (Q / "report").mkdir(exist_ok=True)
  (Q / f"report/{stage}.md").write_text("\n".join(L) + "\n")
  (Q / f"report/{stage}.json").write_text(json.dumps({"cells": res, "harmed": harmed}, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
