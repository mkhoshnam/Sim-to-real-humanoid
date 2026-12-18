"""Step 15 report: fresh seeds 9000-9005 with sensor + camera noise (output/vla/step15/<cond>_s<seed>.json).

Checks that every condition has all 6 batches of 64 episodes and that layouts / instructions match row by row,
then prints success, the strict metric (success and no other object moved > 3 cm), falls, failure stages,
block / cylinder split and paired McNemar tests (pre-set primary: v7d2 vs v7d4, z >= 1.96).
  python3 scripts/vla/report_step15.py
"""
import json
import math
from math import comb
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "output/vla/step15"
SEEDS = range(9000, 9006)
CONDS = ["v7d4", "v7d2", "v5pre", "v7d2at4"]


def load(c):
  eps, delays = [], []
  for s in SEEDS:
    d = json.load(open(R / f"{c}_s{s}.json"))
    assert len(d["episodes"]) == 64, (c, s)
    eps += d["episodes"]
    delays += d["summary"].get("vla", {}).get("delay_ticks", []) or []
  return eps, delays


def kind(e):
  return [o for o in e["objects"] if o["slot"] == e["target"]][0]["kind"]


def outcome(e):
  """Mutually exclusive, same order as the evaluator's summary["outcome"] (isaac_vla_scene.py)."""
  if e["success"]:
    return "success"
  if e["placed_ever"]:
    return "placed_lost"
  if e["fell"]:
    return "fell"
  if e["first_lifted"] >= 0 and e["first_lifted"] != e["target"]:
    return "wrong_first"
  if e["lifted"]:
    return "lifted_not_placed"
  return "reached_not_lifted" if e["reached"] else "not_reached"


def strict(e):
  return bool(e["success"]) and not e.get("other_moved")


def mcnemar(A, B, f):
  w = sum(1 for x, y in zip(A, B) if f(x) and not f(y))
  l = sum(1 for x, y in zip(A, B) if f(y) and not f(x))
  n = w + l
  p = min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n) if n else 1.0
  return w, l, (w - l) / math.sqrt(n) if n else 0.0, p


D = {c: load(c)[0] for c in CONDS}
ref = D[CONDS[0]]
for c in CONDS[1:]:
  assert all(x["instruction"] == y["instruction"] and x["target"] == y["target"] for x, y in zip(ref, D[c])), c
print("#### Step 15 measured results (fresh seeds 9000-9005, sensor + camera noise, 384 episodes each)\n")
print("| Condition | Success | Strict (no other object moved) | Placed, then lost | Fell (never placed) | "
      "Wrong object first | Lifted, not placed | Reached, not lifted | Not reached | Block | Cylinder |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for c, E in D.items():
  n = len(E)
  k = {o: sum(1 for e in E if outcome(e) == o) for o in
       ("success", "placed_lost", "fell", "wrong_first", "lifted_not_placed", "reached_not_lifted", "not_reached")}
  assert sum(k.values()) == n
  b = [e["success"] for e in E if kind(e) == "block"]
  y = [e["success"] for e in E if kind(e) != "block"]
  print(f"| {c} | {k['success']}/{n} ({100 * k['success'] / n:.1f}%) | "
        f"{sum(strict(e) for e in E)}/{n} ({100 * sum(strict(e) for e in E) / n:.1f}%) | {k['placed_lost']} | {k['fell']} | "
        f"{k['wrong_first']} | {k['lifted_not_placed']} | {k['reached_not_lifted']} | {k['not_reached']} | "
        f"{100 * sum(b) / len(b):.1f}% | {100 * sum(y) / len(y):.1f}% |")
print("\nOutcome columns are mutually exclusive and sum to the episode count (evaluator order).")
print()
for a, b_, tag in [("v7d2", "v7d4", "PRIMARY"), ("v7d2", "v5pre", ""), ("v7d4", "v5pre", ""),
                   ("v7d2", "v7d2at4", "delay effect, same 2-step plans"),
                   ("v7d2at4", "v7d4", "plan quality at equal delay")]:
  for name, f in (("success", lambda e: bool(e["success"])), ("strict", strict)):
    w, l, z, p = mcnemar(D[a], D[b_], f)
    print(f"- {a} vs {b_} ({name}{', ' + tag if tag else ''}): {w} wins / {l} losses, z = {z:.2f}, exact p = {p:.4f}")
w, l, z, p = mcnemar(D["v7d2"], D["v7d4"], lambda e: bool(e["success"]))
print(f"\nPrimary criterion (v7d2 vs v7d4, success, z >= 1.96): {'PASSED' if z >= 1.96 else 'NOT MET'} (z = {z:.2f}).")
