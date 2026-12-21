"""Step 35D (offline, CPU, exploratory and bounded): which observation group carries the engine difference in the
policy's first local decision after a 35C hand-over?

For every matched pair (same source, object, rate, run and layout; MuJoCo vs Isaac) at the first local tick u = until[e]
(both engines alive at u and u+1), the frozen v17b 5400 ONNX policy (output/deploy/v17b5400/policy.onnx, executed here in
numpy) is evaluated on the recorded observations. Validation first: pi(obs[t]) must reproduce the logged applied action
obs[t+1, 40:50].
Outcome: the clamped grip command clip(a[9], -1, 1) (what the rate limiter acts on) and the arm/waist command a[0:9].
Attribution per input group g, both directions: fwd = f(o_IS with g from MJ) - f(o_IS); rev = f(o_MJ) - f(o_MJ with g
from IS); attr = (fwd + rev) / 2. Interaction = full difference - sum of attr. The previous action is identical at u
(shared replay up to u), so its attribution must be 0 (negative control). Only recorded real-robot-type inputs are
swapped; simulator state is not used.
Switch "end" (rate has acted during the shared first attempt) is the main case; "on" (rate has not acted yet) a control.

Usage: .venv/bin/python -B scripts/vla/q24/analyze_q35d.py   ->  output/vla/q35/report_d/report.md, summary.json
"""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[3]
Q = ROOT / "output/vla/q35"
OUT = Q / "report_d"
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
SRCS = ["M", "I"]
CONDS = ["c07", "base", "c13"]
GROUPS = {"arm_pos": list(range(0, 10)), "hand_pos": list(range(10, 17)), "arm_vel": list(range(17, 27)),
          "hand_vel": list(range(27, 34)), "imu": list(range(34, 40)), "prev_action": list(range(40, 50)),
          "cam_object": list(range(50, 55)) + list(range(60, 63)), "cam_plate": list(range(55, 60))}


class Policy:
  def __init__(self, path):
    m = onnx.load(str(path))
    self.inits = {t.name: numpy_helper.to_array(t).astype(np.float64) for t in m.graph.initializer}
    self.nodes = list(m.graph.node)
    self.inp, self.out = m.graph.input[0].name, m.graph.output[0].name
    assert len(m.graph.input) == 1, "recurrent policy not supported here"

  def __call__(self, x):
    v = dict(self.inits)
    v[self.inp] = np.asarray(x, np.float64)
    for n in self.nodes:
      a = {at.name: onnx.helper.get_attribute_value(at) for at in n.attribute}
      i = [v[k] for k in n.input if k]
      op = n.op_type
      if op == "Gemm":
        A, B = i[0], i[1]
        A = A.T if a.get("transA", 0) else A
        B = B.T if a.get("transB", 0) else B
        y = a.get("alpha", 1.0) * (A @ B) + (a.get("beta", 1.0) * i[2] if len(i) > 2 else 0)
      elif op == "Elu":
        al = a.get("alpha", 1.0)
        y = np.where(i[0] > 0, i[0], al * (np.exp(np.minimum(i[0], 0)) - 1))
      elif op == "Sub":
        y = i[0] - i[1]
      elif op == "Div":
        y = i[0] / i[1]
      elif op == "Add":
        y = i[0] + i[1]
      elif op == "Mul":
        y = i[0] * i[1]
      elif op == "Identity":
        y = i[0]
      elif op == "Constant":
        y = numpy_helper.to_array(a["value"]).astype(np.float64)
      else:
        raise NotImplementedError(op)
      v[n.output[0]] = y
    return v[self.out]


PI = Policy(ROOT / "output/deploy/v17b5400/policy.onnx")


def grip(a):
  return np.clip(a[..., 9], -1, 1)


def validate():
  res = {}
  for e in ["mj", "is"]:
    d = np.load(Q / "a" / f"{e}_base_cyl46x70_s4_r1_trace.npz")
    obs, al = d["obs"], d["alive"]
    ts = [5, 50, 100, 200]
    errs = []
    for t in ts:
      m = al[t] & al[t + 1] & al[min(t + 2, al.shape[0] - 1)]
      errs.append(float(np.abs(PI(obs[t, m]) - obs[t + 1, m, 40:50]).max()))
    res[e] = errs
  return res


def main():
  OUT.mkdir(parents=True, exist_ok=True)
  val = validate()
  rows = {}   # (sw, src, cond, obj) -> dict of arrays over pairs
  for sw in ["end", "on"]:
    for s in SRCS:
      for o in OBJS:
        until = np.load(Q / "c" / f"replay_{sw}" / f"{s}_{o}.npz")["until"]
        for c in CONDS:
          acc = {"full_g": [], "full_arm": [], **{f"g_{g}": [] for g in GROUPS}, **{f"arm_{g}": [] for g in GROUPS},
                 "prev_maxdiff": []}
          for r in (1, 2):
            dm = np.load(Q / "c" / f"mj_{sw}_{s}{c}_{o}_s4_r{r}_trace.npz")
            di = np.load(Q / "c" / f"is_{sw}_{s}{c}_{o}_s4_r{r}_trace.npz")
            T = dm["alive"].shape[0]
            idx = [n for n in range(len(until)) if until[n] < T - 2 and dm["alive"][until[n] + 1, n]
                   and di["alive"][until[n] + 1, n]]
            if not idx:
              continue
            idx = np.array(idx)
            u = until[idx]
            om = dm["obs"][u, idx].astype(np.float64)
            oi = di["obs"][u, idx].astype(np.float64)
            am, ai = PI(om), PI(oi)
            acc["full_g"].append(grip(am) - grip(ai))
            acc["full_arm"].append(np.linalg.norm(am[:, :9] - ai[:, :9], axis=1))
            acc["prev_maxdiff"].append(np.abs(om[:, 40:50] - oi[:, 40:50]).max(1))
            for g, cols in GROUPS.items():
              x = oi.copy()
              x[:, cols] = om[:, cols]
              y = om.copy()
              y[:, cols] = oi[:, cols]
              af, ar = PI(x), PI(y)
              acc[f"g_{g}"].append(((grip(af) - grip(ai)) + (grip(am) - grip(ar))) / 2)
              # arm: share of the arm-command difference moved by swapping g (projection on the full difference)
              dfull = am[:, :9] - ai[:, :9]
              dg = ((af[:, :9] - ai[:, :9]) + (am[:, :9] - ar[:, :9])) / 2
              acc[f"arm_{g}"].append((dg * dfull).sum(1) / np.maximum((dfull * dfull).sum(1), 1e-9))
          rows[(sw, s, c, o)] = {k: np.concatenate(v) for k, v in acc.items() if v}

  L = ["# Step 35D: which input group carries the engine difference in the first local decision? (exploratory)", "",
       "Matched 35C pairs (MuJoCo vs Isaac; same source, object, rate, run, layout) at the first local tick after the "
       "hand-over. Frozen v17b 5400 ONNX policy evaluated in numpy on the recorded observations. Grip = clip(a9, -1, 1). "
       "Attribution = mean of the two swap directions. `scripts/vla/q24/analyze_q35d.py`.", "",
       f"Validation (35A base cyl46x70 run 1, |pi(obs[t]) - logged action| at t = 5/50/100/200): MuJoCo "
       f"{['%.1e' % x for x in val['mj']]}, Isaac {['%.1e' % x for x in val['is']]}.", ""]
  S = {"validation": val, "cells": {}}
  for sw in ["end", "on"]:
    L += [f"## Switch {sw}", "",
          "Mean grip difference MuJoCo minus Isaac at the first local tick, and the part attributed to each group "
          "(pooled over sources and objects; pairs in brackets):", "",
          "| rate | pairs | full | " + " | ".join(GROUPS) + " | interaction |", "|---|---|---|" + "---|" * (len(GROUPS) + 1)]
    for c in CONDS:
      R = [rows[(sw, s, c, o)] for s in SRCS for o in OBJS if (sw, s, c, o) in rows]
      full = np.concatenate([r["full_g"] for r in R])
      at = {g: np.concatenate([r[f"g_{g}"] for r in R]) for g in GROUPS}
      inter = full - sum(at.values())
      S["cells"][f"{sw}/{c}"] = {"n": int(len(full)), "full": float(full.mean()), "abs_full": float(np.abs(full).mean()),
                                 **{g: float(v.mean()) for g, v in at.items()}, "interaction": float(inter.mean()),
                                 "prev_maxdiff": float(np.concatenate([r["prev_maxdiff"] for r in R]).max())}
      L.append(f"| {c} | {len(full)} | {full.mean():+.3f} | " + " | ".join(f"{at[g].mean():+.3f}" for g in GROUPS)
               + f" | {inter.mean():+.3f} |")
    # mean absolute attribution share
    L += ["", "Share of the absolute grip difference: mean |attr_g| / mean |full| (all rates):", "",
          "| " + " | ".join(GROUPS) + " |", "|" + "---|" * len(GROUPS)]
    R = [rows[k] for k in rows if k[0] == sw]
    full = np.concatenate([r["full_g"] for r in R])
    L.append("| " + " | ".join(f"{np.abs(np.concatenate([r[f'g_{g}'] for r in R])).mean() / max(np.abs(full).mean(), 1e-9):.2f}"
                                for g in GROUPS) + " |")
    L += ["", "Arm/waist command: mean projected share of the arm-command difference per group (all rates):", "",
          "| " + " | ".join(GROUPS) + " |", "|" + "---|" * len(GROUPS)]
    L.append("| " + " | ".join(f"{np.concatenate([r[f'arm_{g}'] for r in R]).mean():+.2f}" for g in GROUPS) + " |")
    # rate contrast: change of the engine difference from c07 to c13, per source and object, and its attribution
    L += ["", "Rate contrast of the grip difference, (c13 - c07) of mean(MJ - IS), per source x object, with the "
          "attributed part per group:", "", "| source | object | full | " + " | ".join(GROUPS) + " |",
          "|---|---|---|" + "---|" * len(GROUPS)]
    for s in SRCS:
      for o in OBJS:
        a13, a07 = rows.get((sw, s, "c13", o)), rows.get((sw, s, "c07", o))
        if a13 is None or a07 is None:
          continue
        L.append(f"| {s} | {o} | {a13['full_g'].mean() - a07['full_g'].mean():+.3f} | " + " | ".join(
          f"{a13[f'g_{g}'].mean() - a07[f'g_{g}'].mean():+.3f}" for g in GROUPS) + " |")
    L.append("")
  (OUT / "report.md").write_text("\n".join(L) + "\n")
  (OUT / "summary.json").write_text(json.dumps(S, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
