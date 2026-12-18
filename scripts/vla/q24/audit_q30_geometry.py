"""Step 30 offline scoring only. Compare the delivered actor estimate with the pre-action target pose."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np


def score(path):
    j = json.loads(path.read_text())
    with np.load(path.with_name(path.stem + "_trace.npz")) as z:
        obs, root, quat, objects, orientation, dist, alive = (
            z[k] for k in ("obs", "root_w", "root_q", "obj_w", "obj_q", "d_g", "alive"))
    assert obs.shape[-1] == 63 and np.allclose(np.linalg.norm(quat, axis=2), 1, atol=1e-4)
    fd = j["summary"]["timing_audit"]["first_drive"]
    for radius in (.10, .08, .06):
        excluded, result = Counter(), []
        for i, episode in enumerate(j["episodes"]):
            if fd[i] < 0:
                excluded["never drove"] += 1
                continue
            idx = episode["target"]
            pos = objects[:, i, idx]
            q = orientation[:, i, idx]
            tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1]**2 + q[:, 2]**2), -1, 1)))
            lift = np.flatnonzero(pos[:, 2] > pos[0, 2] + .03)
            end = lift[0] if lift.size else len(pos)
            tip = bool((tilt[:end] > 30).any())
            # obs[t+1] is the packet before the next action. Poses at t are after physics tick t.
            hits = np.flatnonzero((dist[:end, i] <= radius) & alive[:end, i] & (np.arange(end) >= fd[i]))
            if not len(hits) or hits[0]+1 >= len(pos):
                excluded["no crossing"] += 1
                continue
            t = hits[0]
            if tilt[:t+1].max() >= 5:
                excluded["prior tilt"] += 1
                continue
            packet = obs[t+1, i, 50:55]
            if not packet[3]:
                excluded["invalid"] += 1
                continue
            v = pos[t] - root[t, i]
            w, x, y, z = quat[t, i]
            u = -np.array([x, y, z])
            truth = v + 2 * np.cross(u, w*v + np.cross(u, v))
            err = 1000 * (packet[:3] - truth)
            ob = episode["objects"][idx]
            result.append([tip, episode["success"], ob["kind"] == "cylinder", round(1000*ob["dims"][-1]),
                           *err, np.linalg.norm(err[:2]), 1000 * packet[4]])
        print(path.name, round(radius*100), "cm", len(result), "included", dict(excluded))
        if not result:
            continue
        a = np.asarray(result)
        print("cohort, n, kept, medians of signed x/y/z, horizontal norm (mm), tracker age (ms)")
        for name, mask in [("all", a[:,0] >= 0), ("tall cylinders", (a[:,2] == 1) & (a[:,3] >= 58))]:
            for tip in (0, 1):
                group = a[mask & (a[:,0] == tip)]
                if len(group):
                    print(name, "early tip" if tip else "no tip", len(group), int(sum(group[:,1])),
                          np.round(np.median(group[:,4:], axis=0), 2))
        if radius == .08:
            for h in sorted(set(a[:,3])):
                g = a[a[:,3] == h]
                print("height mm, n, early tips, median z error mm", int(h), len(g), int(sum(g[:,0])),
                      round(float(np.median(g[:,6])), 2))


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["output/vla/q30/dev/base.json"]:
        score(Path(arg))
