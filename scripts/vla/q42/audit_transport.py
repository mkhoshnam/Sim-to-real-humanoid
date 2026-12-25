"""Exploratory audit of existing Step 42 and Step 40 trajectories. No controller calls.
From repo root: .venv/bin/python -B scripts/vla/q42/audit_transport.py
State is used strictly for evaluation. All distances in metres. Arrays use sample x layout.
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/vla/q24"))
import analyze_q31b3 as scoring

DATA = ROOT / "output/vla"
OBJECTS = ("cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70")
COUNTS = ("stable", "no_lift", "no_entry", "entry_lost", "entry_ended", "fall",
          "held_before_half_10mm", "held_before_half_20mm", "half_10mm", "cross_5mm",
          "cross_10mm", "cross_20mm", "cross_10mm_far", "far", "cross_10mm_close")


def extent(q, shape, half_height):
    # Vertical support function of an ideal box or cylinder. Quaternion order wxyz.
    assert shape in OBJECTS
    w, x, y, z = np.moveaxis(q, -1, 0)
    nz = np.clip(np.abs(1 - 2 * (x*x + y*y)), 0, 1)
    if shape.startswith("box"):
        return half_height*nz + .023*(abs(2*(x*z-w*y)) + abs(2*(y*z+w*x)))
    radius = .027 if shape.startswith("cyl54") else .023
    return half_height*nz + radius*np.sqrt(1 - nz*nz)


def best_pass(progress, clear, live):
    """Best minimum clearance on samples after leaving 25% through first reaching 75%.
    A return to <=25% starts a new candidate. Repeated samples beyond 75% cannot improve it.
    """
    running = np.full(progress.shape[1], -np.inf)
    best = running.copy()
    for u, c, ok in zip(progress, clear, live):
        running = np.where(u <= .25, np.inf, np.minimum(running, c))
        best = np.where((u >= .75) & ok, np.maximum(best, running), best)
    return best


def measure(path, engine, plate_xy, shape):
    with np.load(path) as f:
        d = {k: f[k] for k in f.files if k not in ("shape", "obs", "contact_bodies")}
    sc = scoring.score(d, engine, plate_xy)
    n = scoring.END
    ticks = np.arange(n)[:, None]
    live = ticks < np.minimum(d["alive"].sum(0) - int(engine == "mj"), n)
    pos = d["obj_pos"][:n]
    vec = plate_xy - pos[0, :, :2]
    dist = np.linalg.norm(vec, axis=-1)
    assert np.all(dist > .10)
    prog = ((pos[:, :, :2] - pos[0, :, :2])*vec).sum(2)/(vec*vec).sum(1)
    clear = pos[:, :, 2] - d["table_h"] - extent(d["obj_quat"][:n], shape, float(d["half_h"]))
    close = d["d_g"][:n] < .06
    mid = scoring.first((prog >= .50) & live)
    idx = np.arange(len(mid))
    stable = sc["stable"]
    assert np.all(mid[stable] < n)
    def window(height):
        # Six observations span 100 ms. Neither a static hold nor proof of contact.
        keep = (ticks < mid) & (clear >= height) & live & close
        return np.lib.stride_tricks.sliding_window_view(keep, 6, axis=0).all(-1).any(0)
    best = best_pass(prog, clear, live)
    near = best_pass(prog, np.where(close, clear, -np.inf), live)
    far = dist > .25
    v = [stable, sc["no_lift"], sc["no_entry"], sc["entry_lost"], sc["entry_lost"] & sc["ended"], sc["fall"]]
    v.extend(stable & x for x in (window(.01), window(.02), clear[np.minimum(mid, n-1), idx] >= .01,
                                 best >= .005, best >= .01, best >= .02, (best >= .01) & far, far, near >= .01))
    assert np.all(np.sum(v[:4],axis=0)==1)
    return np.stack(v, axis=-1)


def collect(step, policy, domain, arm):
    rows = []
    eng = "is" if domain in ("is","isaac") else "mj"
    if step == 42:
        root, seeds, reps = DATA/"q42/runs", range(18,24), (1,)
    else:
        root, seeds, reps = DATA/"q40/full", range(13,16), (1,2)
    for seed in seeds:
        for obj in OBJECTS:
            k = f"{obj}_s{seed}"
            init = f"nom_orig_{k}" if step == 42 else f"v17b_mj_base_{k}_r1"
            with np.load(root / f"{init}_init.npz") as f:
                plate = f["init_plate_pos"][:, :2]
            for r in reps:
                name = f"{domain}_{arm}_{k}" if step == 42 else f"{policy}_{domain}_{arm}_{k}_r{r}"
                rows.append(measure(root / f"{name}_trace.npz", eng, plate, obj))
    v = np.stack(rows).reshape(len(seeds), len(OBJECTS), len(reps), 128, -1)
    print(step, policy, domain, arm, *v.sum((0,1,2,3)), flush=True)
    return v


def compare(a, b, label):
    """Conditional on seeds. Preserve the four shapes and all repeats per reset together."""
    rng = np.random.default_rng(2312)
    print("Paired delta in pp:", label, flush=True)
    for metric in ("stable", "cross_5mm", "cross_10mm", "cross_20mm", "held_before_half_10mm"):
        k = COUNTS.index(metric)
        delta = (a[..., k].astype(float) - b[..., k]).mean(axis=(1, 2)) * 100
        boot = np.zeros(10000)
        for row in delta:
            boot += row[rng.integers(len(row), size=(len(boot), len(row)))].mean(axis=1) / len(delta)
        print(metric, round(delta.mean(),2), np.quantile(boot,[.025,.975]).round(2),
              "by seed", delta.mean(1).round(2), flush=True)


def main():
    print("step policy domain arm", *COUNTS)
    cells = {}
    for dom, arm in (("nom","orig"), ("isaac","orig"), ("P2","orig"), ("P2","cmd"), ("isaac","cmd")):
        cells[dom, arm] = collect(42, "v17b", dom, arm)
    for dom in ("isaac", "P2"):
        compare(cells[dom, "cmd"], cells[dom, "orig"], f"42 {dom} cmd minus orig")
    for pol in ("v17b","v13","v15","v19c"):
        for engine in ("mj","is"):
            cells[engine, pol] = collect(40, pol, engine, "base")
    for engine in ("mj", "is"):
        compare(cells[engine, "v13"], cells[engine, "v17b"], f"40 {engine} v13 minus v17b")


if __name__ == "__main__":
    main()
