"""Step 62: train the "which reading to trust" network on the stills logs of development rounds.

  uv run python scripts/gauge_trust_train.py --train dev_gauge_s6 dev_gauge_s7 --choose dev_gauge_s5

``--train``: rounds to learn from (answer: was the reading within 2 % of the true value; the gauge value is a training
answer the user allowed). ``--choose``: rounds on which the line is chosen: the lowest predicted chance at which no
round's answer is wrong, plus a margin. Test rounds must be neither.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from g1pp import gauge_trust as GT

ROUNDS = Path("output/inspect/round_learned")


def load(name: str) -> list[tuple[dict, float]]:
  d = json.loads((ROUNDS / f"{name}_stills.json").read_text())
  readings, truth = defaultdict(lambda: defaultdict(list)), {}
  for s in d["stills"]:
    truth[s["round"]] = s["value"]
    for reader, r in s["raw"].items():
      readings[s["round"]][reader].append(r)
  return [(readings[i], truth[i]) for i in sorted(truth)]


def score(trust: GT.Trust, rounds: list, line: float) -> tuple[float, float]:
  right = wrong = 0
  for readings, truth in rounds:
    value, p = trust.best(readings)
    if value is not None and p > line:
      right += abs(value - truth) <= GT.TOL
      wrong += abs(value - truth) > GT.TOL
  return right / len(rounds), wrong / len(rounds)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--train", nargs="+", required=True)
  ap.add_argument("--choose", nargs="+", required=True)
  ap.add_argument("--test", nargs="*", default=[])
  ap.add_argument("--weights", default=str(GT.WEIGHTS))
  args = ap.parse_args()
  torch.manual_seed(1)
  xs, ys = [], []
  for name in args.train:
    for readings, truth in load(name):
      x, values = GT.features(readings)
      xs.append(x)
      ys.append(np.abs(values - truth) <= GT.TOL)
  x, y = torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys)).float()
  net = GT.Net()
  opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 40)
  loss_fn = torch.nn.BCEWithLogitsLoss()
  for _ in range(40):
    for i in torch.randperm(len(x)).split(256):
      opt.zero_grad()
      loss_fn(net(x[i]), y[i]).backward()
      opt.step()
    sched.step()
  path = Path(args.weights)
  path.parent.mkdir(parents=True, exist_ok=True)
  torch.save({"model": net.state_dict(), "line": 0.5}, path)
  trust = GT.Trust(path)
  choose = [r for name in args.choose for r in load(name)]
  wrong_p = [p for readings, truth in choose for value, p in [trust.best(readings)]
             if value is not None and abs(value - truth) > GT.TOL]
  # above every wrong answer seen, then half-way further towards 1 (in log-odds distance terms, a margin)
  top = max(wrong_p, default=0.5)
  line = max(0.9, top + 0.5 * (1.0 - top))
  torch.save({"model": net.state_dict(), "line": line}, path)
  print(f"{len(x)} readings, right {float(y.mean()):.3f}; highest wrong answer on the choosing rounds {top:.4f} -> line {line:.4f}")
  for name in args.choose + args.test:
    rounds = load(name)
    for label, at in (("line", line), ("0.9", 0.9), ("0.5", 0.5)):
      right, wrong = score(trust, rounds, at)
      print(f"{name}: at {label} ({at:.4f}) read right {right:.3f}, wrong {wrong:.3f}, not sure {1 - right - wrong:.3f}")


if __name__ == "__main__":
  main()
