"""Offline (CPU): what the innovation gate does to the frozen v17b policy's OUTPUT on recorded Step 35B replays.

cross = mean |pi(o_MJ) - pi(o_IS)| under identical commands (lower = the simulators look more alike to the policy).
distortion = mean |pi(gated o) - pi(o)| within an engine (lower = less change to what the policy does today).
These are open-loop one-step numbers: they say nothing about task success.
Usage: .venv/bin/python -B scripts/vla/q41/gate_effect.py -> output/vla/q41/gate_effect.md
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1] / "q24")]
import innovation_premise as P  # noqa: E402
from analyze_q35d import PI  # noqa: E402

POS = {"finger": list(range(10, 17)), "arm": P.ARM_IN_OBS}


def soft(e, tau):
  return np.sign(e) * np.maximum(np.abs(e) - tau, 0.0)


def gated(d, p, v, tau, mode, lam):
  o = d["obs"].astype(np.float64).copy()
  if mode in ("velocity predicted", "velocity predicted + finger gate", "velocity predicted + finger and arm gate"):
    o[:, :, 17:34] = v
  if mode == "gate everything":
    for g, cols in (("finger", POS["finger"]), ("arm", POS["arm"])):
      vc = [17 + c for c in cols]
      o[:, :, vc] = v[:, :, cols] + soft(o[:, :, vc] - v[:, :, cols], lam * tau[f"{g} velocity"])
  if mode in ("gate everything", "velocity predicted + finger gate", "velocity predicted + finger and arm gate"):
    names = ["finger"] if mode == "velocity predicted + finger gate" else ["finger", "arm"]
    for g in names:
      cols = POS[g]
      o[:, :, cols] = p[:, :, cols] + soft(o[:, :, cols] - p[:, :, cols], lam * tau[f"{g} position"])
  return o


def main():
  rep = P.ROOT / "output/vla/q35/b"
  train = []
  for f in sorted(rep.glob("mj_*_r1_trace.npz")):
    d = P.load(f)
    train.append((d, P.commands(d)))
  C, D = P.fit(train)
  import json
  band = json.loads((P.OUT / "premise.json").read_text())["band_q90"]
  tau = {g: np.array(t) for g, t in band.items()}
  modes = [("original", 1.0), ("velocity predicted", 1.0), ("velocity predicted + finger gate", 1.0),
           ("velocity predicted + finger and arm gate", 1.0), ("gate everything", 0.5), ("gate everything", 1.0)]
  acc = {m: {k: [] for k in ("cg", "ca", "dg", "da")} for m in modes}
  for f in sorted(rep.glob("mj_*_trace.npz")):
    M, I = P.load(f), P.load(rep / ("is_" + f.name[3:]))
    pm, vm = P.predict(M, P.commands(M), C, D)
    pi, vi = P.predict(I, P.commands(I), C, D)
    live = (M["alive"] & I["alive"]).astype(bool)
    live[:2] = False
    base = {"m": PI(M["obs"][live].astype(np.float64)), "i": PI(I["obs"][live].astype(np.float64))}
    for mode, lam in modes:
      a = PI(gated(M, pm, vm, tau, mode, lam)[live])
      b = PI(gated(I, pi, vi, tau, mode, lam)[live])
      r = acc[(mode, lam)]
      r["cg"].append(np.abs(np.clip(a[:, 9], -1, 1) - np.clip(b[:, 9], -1, 1)).mean())
      r["ca"].append(np.linalg.norm(a[:, :9] - b[:, :9], axis=1).mean())
      r["dg"].append(np.mean([np.abs(np.clip(x[:, 9], -1, 1) - np.clip(base[s][:, 9], -1, 1)).mean()
                              for s, x in (("m", a), ("i", b))]))
      r["da"].append(np.mean([np.linalg.norm(x[:, :9] - base[s][:, :9], axis=1).mean() for s, x in (("m", a), ("i", b))]))
  L = ["# Effect of innovation gating on the policy output (identical commands, first 3 s, camera untouched)", "",
       "| observation given to the policy | cross grip | cross arm | distortion grip | distortion arm |",
       "|---|---|---|---|---|"]
  for mode, lam in modes:
    r = acc[(mode, lam)]
    name = mode + (f" (band x {lam})" if "gate" in mode else "")
    L.append(f"| {name} | " + " | ".join(f"{np.mean(r[k]):.3f}" for k in ("cg", "ca", "dg", "da")) + " |")
  (P.OUT / "gate_effect.md").write_text("\n".join(L) + "\n")
  print("\n".join(L))


if __name__ == "__main__":
  main()
