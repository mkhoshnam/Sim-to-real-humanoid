"""Shadow test of a possible inspection request using delivered camera estimates and finger encoders.
The controller is never called. Metrics use evaluator-only poses after the first request.
"""
import json
from pathlib import Path
import numpy as np
if __package__:
    from .audit_transport import DATA, OBJECTS, extent, scoring
else:
    from audit_transport import DATA, OBJECTS, extent, scoring

NAMES = json.loads((DATA.parent / "deploy/v17b5400/deploy_spec.json").read_text())
N = NAMES["observation"]["obs_joint_names"]
FINGERS = [N.index(f"right_hand_{name}_0_joint") for name in ("index", "middle")]
DEFAULT = np.array([NAMES["joints"][N[k]]["default_pos"] for k in FINGERS])


def request(obs):
    """First time a fresh camera measurement reports a rise with both fingers bent."""
    visible = obs[:, :, 53] > .5
    new = visible & (obs[:, :, 54] == 0)
    first = scoring.first(new)
    z = obs[:, :, 52]
    base = z[np.minimum(first, len(obs) - 1), np.arange(len(first))]
    bent = ((obs[:, :, FINGERS] + DEFAULT) > .3).all(-1)
    return scoring.first(new & (z > base + .03) & bent)


def check(f, engine, plate, obj):
    with np.load(f) as z:
        t = request(z["obs"][:599])
        pos = z["obj_pos"][:599]
        live = np.arange(599)[:, None] < z["alive"].sum(0) - int(engine == "mj")
        h = pos[:, :, 2] - z["table_h"] - extent(z["obj_quat"][:599], obj, float(z["half_h"]))
        close = z["d_g"][:599] < .06
    # obs[t] is pre-step. Grade against post-step samples t-1..t+4.
    v = plate - pos[0, :, :2]
    progress = ((pos[:, :, :2]-pos[0, :, :2])*v).sum(2)/(v*v).sum(1)
    mid = scoring.first((progress >= .5) & live)
    k = np.arange(len(t))
    j = np.maximum(0, t - 1)
    fired = (t > 0) & (t < 599) & live[j, k]
    ok = live & (h >= .01) & close
    ready = fired & ok[j, k]
    early = ready & (j < mid)
    window = np.lib.stride_tricks.sliding_window_view(ok, 6, axis=0).all(-1)
    lasts = early & (j+5 < mid) & (j < len(window)) & window[np.minimum(j, len(window)-1), k]
    return np.array([a.sum() for a in (fired, ready, early, lasts)])


def main():
    root = DATA / "q40/full"
    print("policy engine fired clear_and_close also_before_half also_100ms")
    for policy in ("v13", "v17b"):
        for engine in ("mj", "is"):
            counts = np.zeros(4, dtype=int)
            for seed in range(13, 16):
                for obj in OBJECTS:
                    k = f"{obj}_s{seed}"
                    with np.load(root / f"v17b_mj_base_{k}_r1_init.npz") as init:
                        plate = init["init_plate_pos"][:, :2]
                    for rep in (1, 2):
                        f = root / f"{policy}_{engine}_base_{k}_r{rep}_trace.npz"
                        counts += check(f, engine, plate, obj)
            print(policy, engine, *counts, flush=True)


if __name__ == "__main__":
    main()
