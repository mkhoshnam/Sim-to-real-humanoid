"""Summarise the big fresh-seed VLA test (output/vla/big_<model>_<clean|noise|pair>_s<seed>.json).

  cd output/vla; python3 bigsum.py v4 v5 v6 expert          # per condition: success, placed-ever, failures
  python3 bigsum.py --paired v5 v6                           # McNemar on the same episodes (v5-only vs v6-only)
Splits: target shape (block / cylinder) and pair type (object / plate: both instructions of a pair successful).
"""
import glob
import json
import math
import sys

args = sys.argv[1:]
paired = "--paired" in args
models = [a for a in args if not a.startswith("--")] or ["v4", "v5", "expert"]


def runs(m, cond):
  return {f: json.load(open(f)) for f in sorted(glob.glob(f"big_{m}_{cond}_s*.json"))}


def shape(e):
  return [o for o in e["objects"] if o["slot"] == e["target"]][0]["kind"]


def pct(k, n):
  return f"{100 * k / n:5.1f}" if n else "   - "


if paired:
  a, b = models[:2]
  only_a = only_b = 0
  for cond in ["clean", "noise", "pair"]:
    for f, ra in runs(a, cond).items():
      rb = json.load(open(f.replace(f"big_{a}_", f"big_{b}_")))
      for ea, eb in zip(ra["episodes"], rb["episodes"]):
        assert ea["instruction"] == eb["instruction"]
        only_a += ea["success"] and not eb["success"]
        only_b += eb["success"] and not ea["success"]
  z = (only_b - only_a) / math.sqrt(max(only_a + only_b, 1))
  print(f"{b} vs {a}: {b}-only {only_b}, {a}-only {only_a}, McNemar z = {z:.2f} (not cluster-adjusted)")
  sys.exit()

tot = {}
for cond in ["clean", "noise", "pair"]:
  print(f"== {cond}")
  for m in models:
    R = runs(m, cond)
    if not R:
      continue
    E = [e for r in R.values() for e in r["episodes"]]
    n = len(E)
    k = sum(e["success"] for e in E)
    t = tot.setdefault(m, [0, 0])
    t[0] += k
    t[1] += n
    p = k / n
    se = math.sqrt(p * (1 - p) / n)
    ever = sum(e["placed_ever"] for e in E)
    lost = sum(e["placed_ever"] and not e["success"] for e in E)
    fell = sum(e["fell"] for e in E)
    blk = [e for e in E if shape(e) == "block"]
    cyl = [e for e in E if shape(e) == "cylinder"]
    line = (f"  {m:7s} n {n} end {100 * p:5.1f} +-{100 * se:.1f} | placed-ever {pct(ever, n)} lost {pct(lost, n)} "
            f"fell {pct(fell, n)} | block {pct(sum(e['success'] for e in blk), len(blk))} (n {len(blk)}) "
            f"cylinder {pct(sum(e['success'] for e in cyl), len(cyl))} (n {len(cyl)})")
    if cond == "pair":
      both = {"object": [0, 0], "plate": [0, 0]}
      for r in R.values():
        Ep = r["episodes"]
        for j in range(0, len(Ep), 2):
          b = both[Ep[j]["pair"]["swap"]]
          b[1] += 1
          b[0] += Ep[j]["success"] and Ep[j + 1]["success"]
      line += (f" | both-in-pair object {both['object'][0]}/{both['object'][1]} "
               f"plate {both['plate'][0]}/{both['plate'][1]}")
    print(line)
    o = {}
    for r in R.values():
      for kk, v in r["summary"]["outcome"]["never_placed_by"].items():
        o[kk] = o.get(kk, 0) + v * len(r["episodes"])
    print("           never placed: " + ", ".join(f"{kk} {100 * v / n:.1f}" for kk, v in o.items()))
print("== pooled")
for m, (k, n) in tot.items():
  print(f"  {m:7s} {k}/{n} = {100 * k / n:.1f}%")
