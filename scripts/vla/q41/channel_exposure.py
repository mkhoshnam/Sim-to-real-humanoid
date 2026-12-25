"""Offline (CPU): which sensor channel would make the frozen v17b policy act differently in the two engines when the
commands are identical? Uses the Step 35B open-loop replays (same command sequence in MuJoCo and Isaac, same layouts),
so any observation difference comes from the engine alone. Only recorded actor inputs are read.

exposure(c) = mean |pi(o_MJ with channel c taken from Isaac) - pi(o_MJ)|, and the same from the Isaac side, averaged.
Usage: .venv/bin/python -B scripts/vla/q41/channel_exposure.py -> output/vla/q41/exposure.{md,json}
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/vla/q24"))
from analyze_q35d import PI  # frozen v17b 5400 ONNX evaluated in numpy  # noqa: E402

Q = ROOT / "output/vla/q35/b"
OUT = ROOT / "output/vla/q41"
CH = {"finger encoders": list(range(10, 17)) + list(range(27, 34)), "arm position": list(range(0, 10)),
      "arm velocity": list(range(17, 27)), "IMU": list(range(34, 40)),
      "camera object": list(range(50, 55)) + list(range(60, 63)), "camera plate": list(range(55, 60))}
WIN = {"0-0.5 s": (0, 25), "0.5-1.5 s": (25, 75), "1.5-3 s": (75, 150)}


def within(engine):
  """Same control as above but between run 1 and run 2 of one engine: noise and non-determinism floor."""
  acc = {w: {c: {"grip": [], "arm": [], "obs": []} for c in list(CH) + ["all"]} for w in WIN}
  for f in sorted(Q.glob(f"{engine}_*_r1_trace.npz")):
    m, i = np.load(f), np.load(Q / f.name.replace("_r1_", "_r2_"))
    add(acc, m, i)
  return mean(acc)


def add(acc, m, i):
  om, oi = m["obs"][:150].astype(np.float64), i["obs"][:150].astype(np.float64)
  live = (m["alive"][:150] & i["alive"][:150]).astype(bool)
  prev = 0.0
  for w, (a, b) in WIN.items():
    x, y = om[a:b][live[a:b]], oi[a:b][live[a:b]]
    prev = max(prev, float(np.abs(x[:, 40:50] - y[:, 40:50]).max()))
    px, py = PI(x), PI(y)
    for c, cols in list(CH.items()) + [("all", list(range(63)))]:
      x2, y2 = x.copy(), y.copy()
      x2[:, cols], y2[:, cols] = y[:, cols], x[:, cols]
      d1, d2 = PI(x2) - px, PI(y2) - py
      acc[w][c]["grip"].append(((np.abs(np.clip(px + d1, -1, 1) - np.clip(px, -1, 1))[:, 9]
                                 + np.abs(np.clip(py + d2, -1, 1) - np.clip(py, -1, 1))[:, 9]) / 2).mean())
      acc[w][c]["arm"].append(((np.linalg.norm(d1[:, :9], axis=1) + np.linalg.norm(d2[:, :9], axis=1)) / 2).mean())
      acc[w][c]["obs"].append(np.abs(x[:, cols] - y[:, cols]).mean())
  return prev


def mean(acc):
  return {w: {c: {k: float(np.mean(v)) for k, v in d.items()} for c, d in r.items()} for w, r in acc.items()}


def main():
  OUT.mkdir(parents=True, exist_ok=True)
  acc = {w: {c: {"grip": [], "arm": [], "obs": []} for c in list(CH) + ["all"]} for w in WIN}
  pairs, prevdiff = 0, 0.0
  for f in sorted(Q.glob("mj_*_trace.npz")):
    g = Q / ("is_" + f.name[3:])
    if not g.exists():
      continue
    m, i = np.load(f), np.load(g)
    pairs += 1
    prevdiff = max(prevdiff, add(acc, m, i))
  res, wm, wi = mean(acc), within("mj"), within("is")
  L = ["# Which channel exposes the policy to the engine difference under identical commands (v17b, Step 35B replays)", "",
       f"{pairs} matched MuJoCo / Isaac trace pairs, 128 layouts each. Previous-action inputs differ by at most "
       f"{prevdiff:.1e} (negative control). Exposure = change of the policy output when that channel is taken from the "
       "other engine. Grip is in command units (-1 open .. +1 closed), arm is the norm of the 9 arm actions.", ""]
  for w in WIN:
    L += [f"## {w}", "", "Cross = MuJoCo vs Isaac. MJ / IS = run 1 vs run 2 of the same engine (noise floor).", "",
          "| channel | grip cross | grip MJ | grip IS | arm cross | arm MJ | arm IS | obs cross | obs MJ | obs IS |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in sorted(CH, key=lambda c: -res[w][c]["grip"]) + ["all"]:
      r, a1, a2 = res[w][c], wm[w][c], wi[w][c]
      L.append(f"| {c} | {r['grip']:.3f} | {a1['grip']:.3f} | {a2['grip']:.3f} | {r['arm']:.3f} | {a1['arm']:.3f} | "
               f"{a2['arm']:.3f} | {r['obs']:.4f} | {a1['obs']:.4f} | {a2['obs']:.4f} |")
    L.append("")
  (OUT / "exposure.md").write_text("\n".join(L))
  (OUT / "exposure.json").write_text(json.dumps({"cross": res, "within_mj": wm, "within_is": wi}, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
