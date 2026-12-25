"""Step 43 screen scoring (offline), rules registered in NOTES step43 step 5. Simulator state is used only here.

  uv run python scripts/vla/q43/analyze.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts/vla/q24"), str(ROOT / "scripts/vla/q42")]
import analyze_q31b3 as B  # noqa: E402
import audit_transport as T  # noqa: E402

Q = ROOT / "output/vla/q43"
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
SEEDS = [24, 25, 26]
POLS = ["v17b", "v19c", "v20a", "v20b"]
ENG = {"mj": "MuJoCo", "is": "Isaac"}


def cell(pol, eng):
  """(stable, fall, clear10) with shape (seeds, objects, 128); None if a run is missing."""
  S, F, C = [], [], []
  for sd in SEEDS:
    rows = [[], [], []]
    for o in OBJS:
      f, init = Q / f"runs/{pol}_{eng}_{o}_s{sd}_trace.npz", Q / f"runs/v17b_mj_{o}_s{sd}_init.npz"
      if not f.exists() or not init.exists():
        return None
      with np.load(f) as z:
        d = {k: z[k] for k in z.files if k not in ("shape", "obs", "contact_bodies")}
      plate = np.load(init)["init_plate_pos"][:, :2]
      sc = B.score(d, eng, plate)
      n = B.END
      live = np.arange(n)[:, None] < np.minimum(d["alive"].sum(0) - int(eng == "mj"), n)
      pos = d["obj_pos"][:n]
      v = plate - pos[0, :, :2]
      prog = ((pos[:, :, :2] - pos[0, :, :2]) * v).sum(2) / (v * v).sum(1)
      clear = pos[:, :, 2] - d["table_h"] - T.extent(d["obj_quat"][:n], o, float(d["half_h"]))
      for r, x in zip(rows, (sc["stable"], sc["fall"], sc["stable"] & (T.best_pass(prog, clear, live) >= 0.01))):
        r.append(x)
    for L, r in zip((S, F, C), rows):
      L.append(np.stack(r))
  return tuple(np.stack(x).astype(float) for x in (S, F, C))


def boot(diff, n=10000, seed=0):
  """diff (seeds, ..., 128): 95 % interval, layout indices resampled within each seed (all objects together)."""
  rng = np.random.default_rng(seed)
  per = diff.reshape(diff.shape[0], -1, diff.shape[-1]).mean(1)
  m = sum(row[rng.integers(0, len(row), (n, len(row)))].mean(1) for row in per) / len(per)
  return 100 * diff.mean(), 100 * np.quantile(m, 0.025), 100 * np.quantile(m, 0.975)


def main():
  cells = {(p, e): c for p in POLS for e in ENG if (c := cell(p, e)) is not None}
  L = ["# Step 43 screen: stable finish, seeds 24-26, 1,536 episodes per cell", "",
       "| policy | engine | stable % | minus v17b, pp | falls % | stable and 10 mm clear % | "
       + " | ".join(OBJS) + " |", "|" + "---|" * (6 + len(OBJS))]
  res = {}
  for (p, e), (s, f, c) in cells.items():
    r = {"stable": 100 * s.mean(), "fall": 100 * f.mean(), "clear10": 100 * c.mean(),
         "by_object": dict(zip(OBJS, (100 * s.mean((0, 2))).tolist()))}
    txt = ""
    if p != "v17b" and ("v17b", e) in cells:
      r["vs_v17b"] = boot(s - cells[("v17b", e)][0])
      txt = "{:+.1f} [{:+.1f}, {:+.1f}]".format(*r["vs_v17b"])
    res[f"{p}/{e}"] = r
    L.append(f"| {p} | {ENG[e]} | {r['stable']:.1f} | {txt} | {r['fall']:.1f} | {r['clear10']:.1f} | "
             + " | ".join(f"{r['by_object'][o]:.1f}" for o in OBJS) + " |")
  box = OBJS.index("box46x46x70")
  passed = {}
  for p in ("v20a", "v20b"):
    if all((q, e) in cells for q in (p, "v17b") for e in ENG):
      ok = True
      L.append("")
      for e in ENG:
        d, lo, _ = res[f"{p}/{e}"]["vs_v17b"]
        box_d = 100 * (cells[(p, e)][0][:, box].mean() - cells[("v17b", e)][0][:, box].mean())
        fall_d = res[f"{p}/{e}"]["fall"] - res[f"v17b/{e}"]["fall"]
        ok &= d >= 10.0 and lo > 0 and box_d >= -3.0 and fall_d <= 2.0
        L.append(f"{p} {ENG[e]}: stable {d:+.1f} pp (lower {lo:+.1f}; bar +10), block {box_d:+.1f} (>= -3), "
                 f"falls {fall_d:+.1f} (<= +2)")
      passed[p] = bool(ok)
  if all((q, e) in cells for q in ("v20a", "v20b") for e in ENG):
    L.append("")
    for e in ENG:
      res[f"v20b-v20a/{e}"] = boot(cells[("v20b", e)][0] - cells[("v20a", e)][0])
      L.append("V20b - V20a (what seeing the shape adds), {}: {:+.1f} [{:+.1f}, {:+.1f}] pp".format(
        ENG[e], *res[f"v20b-v20a/{e}"]))
  if passed:
    both_b = passed.get("v20b") and all(res[f"v20b-v20a/{e}"][0] >= 3.0 for e in ENG)
    pick = ("v20b" if passed.get("v20b") and (both_b or not passed.get("v20a"))
            else "v20a" if passed.get("v20a") else None)
    res["passed"], res["adopt"] = passed, pick
    L += ["", f"Registered verdict: passed {passed}; adopt {pick or 'neither (stop)'}"]
  (Q / "report").mkdir(parents=True, exist_ok=True)
  (Q / "report/screen.md").write_text("\n".join(L) + "\n")
  (Q / "report/screen.json").write_text(json.dumps(res, indent=1))
  print("\n".join(L))


if __name__ == "__main__":
  main()
