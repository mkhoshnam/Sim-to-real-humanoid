"""Step 27 prep (offline, no new simulation): calibrate a waist-settle detector that uses only the noisy encoder signals
the motor policy receives (obs[:, 0] yaw position, obs[:, 17] yaw velocity), on the recorded Step 26b look_fixed turns.

The yaw trajectory during TURN/SELECT does not depend on when the settle check fires (the yaw command ramps to LOOK_YAW
in both phases), so replaying a detector on the recorded signals is exact until the env leaves SELECT in the recording.
Simulator quantities (clean encoder q) are used only to score the detectors offline.
"""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, "scripts/vla/q24")
from look import LOOK_YAW, YAW_TOL  # noqa: E402

DT, VEL = 0.02, 0.05
TURN, SELECT = 2, 3


def turns():
    for f in sorted(glob.glob("output/vla/q26b/look_fixed_*_r?.json")):
        z = np.load(f.replace(".json", "_trace.npz"))
        obs, q, ph = z["obs"], z["q"], z["phase"]
        for i, lg in enumerate(json.load(open(f))["summary"]["look"]):
            if lg.get("turn_end") != "reached":
                continue
            ev = {e["what"]: e["step"] for e in lg["events"]}
            t0, s = ev["trigger"], ev["settled"]
            dflt = np.median(q[:, i, 0] - obs[:, i, 0])
            pn = obs[:, i, 0] + dflt                     # noisy encoder position (what the policy gets)
            vn = obs[:, i, 17]                           # noisy encoder velocity (what the policy gets)
            pc = q[:, i, 0]                              # encoder position without per-step noise (offline scoring)
            vc = np.r_[0.0, np.diff(pc) / DT]
            inside = (ph[:, i] == TURN) | (ph[:, i] == SELECT)
            end = t0 + np.argmin(inside[t0:]) if not inside[t0:].all() else len(ph)  # recording valid until here
            yield dict(f=f, i=i, t0=t0, s=s, pn=pn, vn=vn, pc=pc, vc=vc, end=end)


def slope(x):
    n = len(x)
    t = (np.arange(n) - (n - 1) / 2) * DT
    return (t * x).sum() / (t * t).sum()


def detect(tr, n, k, fuse):
    ok_run = 0
    for t in range(tr["t0"] + n, tr["end"]):
        w = tr["pn"][t - n + 1:t + 1]
        v = slope(w)
        if fuse:  # inverse-variance fusion with the mean of the noisy velocity samples
            sp = 0.01 / np.sqrt(3) / np.sqrt(((np.arange(n) - (n - 1) / 2) ** 2).sum() * DT * DT)
            sv = 0.3 / np.sqrt(3) / np.sqrt(n)
            v = (v / sp ** 2 + tr["vn"][t - n + 1:t + 1].mean() / sv ** 2) / (1 / sp ** 2 + 1 / sv ** 2)
        ok = abs(w.mean() - LOOK_YAW) < YAW_TOL and abs(v) < VEL
        ok_run = ok_run + 1 if ok else 0
        if ok_run >= k:
            return t
    return None


T = list(turns())
inst = sum(abs(tr["vn"][tr["s"]]) < VEL for tr in T)
print(f"turns reached: {len(T)}; noisy instantaneous |v|<{VEL} at the recorded settle step: {inst}")
print(f"recorded settle: turn steps median {np.median([tr['s'] - tr['t0'] for tr in T]):.0f}")
print("detector (window n, sustained k, fuse) | settled | delay vs clean (median, p90 steps) | true |v| at settle "
      "(median, p95, max rad/s) | true |yaw-target| max (rad) | early (before clean)")
for n in (5, 8, 10, 15):
    for k in (1, 3, 5):
        for fuse in (False, True):
            res = [(tr, detect(tr, n, k, fuse)) for tr in T]
            got = [(tr, t) for tr, t in res if t is not None]
            if not got:
                print(n, k, fuse, "none")
                continue
            d = np.array([t - tr["s"] for tr, t in got])
            # true velocity at the decision: mean clean-encoder velocity over the next 3 steps (frames come after it)
            tv = np.array([np.abs(tr["vc"][t:t + 4]).max() for tr, t in got])
            ty = np.array([abs(tr["pc"][t] - LOOK_YAW) for tr, t in got])
            print(f"n={n:2d} k={k} fuse={int(fuse)} | {len(got)}/{len(T)} | {np.median(d):+.0f}, {np.percentile(d, 90):+.0f} |"
                  f" {np.median(tv):.3f}, {np.percentile(tv, 95):.3f}, {tv.max():.3f} | {ty.max():.3f} |"
                  f" {(d < 0).sum()}")
tv = np.array([np.abs(tr["vc"][tr["s"]:tr["s"] + 4]).max() for tr in T])
print(f"clean reference | {len(T)}/{len(T)} | 0 | {np.median(tv):.3f}, {np.percentile(tv, 95):.3f}, {tv.max():.3f}")
