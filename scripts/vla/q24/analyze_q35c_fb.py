"""Step 35C prep (exploratory, offline): how does the closed-loop policy respond to the closing rate in each engine?

Reads the 35A closed-loop traces (seed 4) and the 35B open-loop replays. Per env, cut at the step before its last
alive step (MuJoCo logs the post-reset state on that step). The policy closes, tests, opens and retries; an attempt is a
rising edge of the raw grip command (obs 49, the policy's last grip action) that stays closing >= MIN_ON steps
(shorter runs are blips before contact).
Per cell: sustained-lift rate by attempt 1 / 2 / 3, conditional success per attempt, attempts in failed episodes.
Sim state (object pose) only for the outcome label. Writes output/vla/q35/report_c0/feedback.md and .json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
_argv, sys.argv = sys.argv, [sys.argv[0]]
import analyze_q35a as A  # noqa: E402
sys.argv = _argv

DT = 0.02
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
CONDS = ["c07", "base", "c13"]
Q = Path("output/vla/q35")
OUT = Q / "report_c0"
RNG = np.random.default_rng(0)
MIN_ON = 10  # closing-command runs are bimodal: blips of 2-5 steps vs attempts of >= 10


def feats(d):
  al = d["alive"]
  T, N = al.shape
  te = al.sum(0).astype(int) - 1                      # drop the last alive step
  s = d["obs"][..., 49] > 0                            # raw grip command closing
  dz = d["obj_pos"][..., 2] - d["obj_pos"][0, :, 2]
  up = dz >= A.RISE
  rows = []
  for e in range(N):
    n = te[e]
    # attempts: rising edges of the closing command that stay closing >= MIN_ON steps
    edges = [t for t in range(1, n - MIN_ON) if s[t, e] and not s[t - 1, e] and s[t:t + MIN_ON, e].all()]
    run, t_lh = 0, -1
    for t in range(n):
      run = run + 1 if up[t, e] else 0
      if run >= A.HOLD:
        t_lh = t - A.HOLD + 1
        break
    k = sum(1 for t in edges if t <= t_lh) if t_lh >= 0 else None   # attempt on which the sustained lift starts
    rows.append({"lift_hold": t_lh >= 0, "attempt": k, "n_att": len(edges), "t_lh": t_lh * DT if t_lh >= 0 else None,
                 "alive_s": n * DT})
  return rows


def load(path):
  return feats(np.load(path))


def table(rows_by):
  out = {}
  for k, rows in rows_by.items():
    n = len(rows)
    att = [r["attempt"] for r in rows if r["lift_hold"]]
    m = {"lift_hold": float(np.mean([r["lift_hold"] for r in rows]))}
    for a in [1, 2, 3]:
      m[f"by{a}"] = float(sum(1 for x in att if x is not None and x <= a) / n)
    m["later"] = m["lift_hold"] - m["by3"]
    # conditional success of attempt a among episodes still without a sustained lift that make attempt a
    for a in [1, 2, 3]:
      tried = [r for r in rows if r["n_att"] >= a and not (r["lift_hold"] and r["attempt"] is not None and r["attempt"] < a)]
      m[f"p{a}"] = (float(np.mean([r["lift_hold"] and r["attempt"] == a for r in tried])) if tried else np.nan, len(tried) / n)
    m["n_att_fail"] = float(np.mean([r["n_att"] for r in rows if not r["lift_hold"]] or [np.nan]))
    m["t_lh"] = float(np.median([r["t_lh"] for r in rows if r["lift_hold"]] or [np.nan]))
    out[k] = m
  return out


def main():
  OUT.mkdir(parents=True, exist_ok=True)
  closed, opened = {}, {}
  per = {}
  for e in ["mj", "is"]:
    for c in CONDS:
      rows_c, rows_o = [], []
      for o in OBJS:
        for r in [1, 2]:
          fc = Q / "a" / f"{e}_{c}_{o}_s4_r{r}_trace.npz"
          rc = load(fc)
          rows_c += rc
          per[(e, c, o, r, "closed")] = rc
          src = "M" if e == "mj" else "I"                  # home replay: the engine's own commands
          fo = Q / "b" / f"{e}_{src}{c}_{o}_s4_r{r}_trace.npz"
          ro = load(fo)
          rows_o += ro
          per[(e, c, o, r, "open")] = ro
      closed[f"{e}/{c}"] = rows_c
      opened[f"{e}/{c}"] = rows_o
  tc, to = table(closed), table(opened)

  L = ["# Step 35C prep: how the closed-loop policy recovers from the closing rate (exploratory)", "",
       "35A closed loop (seed 4) vs 35B open-loop replay of the engine's own base commands (MuJoCo replays M, Isaac "
       "replays I). Pooled over 4 objects x 2 runs (1024 episodes per cell). Attempt = rising edge of the raw grip "
       f"command that stays closing >= {MIN_ON} steps; the sustained lift is credited to the last attempt that started "
       "before it. `scripts/vla/q24/analyze_q35c_fb.py`.", "",
       "| loop | engine | rate | sustained lift % | by attempt 1 | by 2 | by 3 | later | P(att 1) | P(att 2 \\| att 1 failed) | P(att 3 \\| 1-2 failed) | attempts in failures | median time to lift s |",
       "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
  for loop, T_ in [("closed", tc), ("open", to)]:
    for e in ["mj", "is"]:
      for c in CONDS:
        m = T_[f"{e}/{c}"]
        ps = " | ".join(f"{100*m[f'p{a}'][0]:.0f} ({100*m[f'p{a}'][1]:.0f}%)" for a in [1, 2, 3])
        L.append(f"| {loop} | {e} | {c} | {100*m['lift_hold']:.1f} | {100*m['by1']:.1f} | {100*m['by2']:.1f} | "
                 f"{100*m['by3']:.1f} | {100*m['later']:.1f} | {ps} | {m['n_att_fail']:.1f} | {m['t_lh']:.2f} |")
  diffs = {}
  (OUT / "feedback.md").write_text("\n".join(L) + "\n")
  json.dump({"closed": tc, "open": to, "diffs": diffs}, open(OUT / "feedback.json", "w"), indent=1)
  print("\n".join(L))


if __name__ == "__main__":
  main()
