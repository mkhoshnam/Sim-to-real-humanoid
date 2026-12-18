"""Step 31A: lowest body-centroid offset after placement (before the last 0.5 s of a fall) vs late falls, per q30i arm.
Offline; simulator state for scoring only."""
import json, sys, numpy as np
sys.path.insert(0, 'scripts/vla/q24')
import fall_diag_q31a as F
R = F.R; DT = 0.02
for arm in ("v17b_lr", "v19c_lr", "v17b_lra", "v19c_lra"):
    rec = []
    for s in F.SEEDS:
        f = R / f"{arm}_{s}_r0"; j = json.loads(f.with_suffix('.json').read_text()); z = np.load(str(f) + '_trace.npz')
        names = list(z['body_names']); alive = z['alive']
        for i, e in enumerate(j['episodes']):
            if not e['placed_ever']: continue
            end = int(np.flatnonzero(alive[:, i])[-1]); s0 = round(e['t_success'] / DT) - 1
            S = F.episode_series(z, i, names); cmd = z['cmd'][:, i]
            # exclude the last 0.5 s before a fall (the fall itself) so the measure reflects the posture leading in
            e2 = end - 25 if e['fell'] else end
            if e2 <= s0: e2 = s0 + 1
            w = slice(s0, e2)
            rec.append((e['fell'], 100 * S['cent_off'][w, 0].min(), cmd[w, 1].min(), cmd[w, 2].min(), 100 * S['wrist'][w, 0].min()))
    a = np.array(rec, float); fell = a[:, 0] == 1
    print(f"## {arm}: placed {len(a)}, fell after placing {fell.sum()}")
    for thr in (2, 0, -2, -4, -6):
        m = a[:, 1] < thr
        print(f"  min centroid fwd < {thr:+d} cm: {m.sum():3d} episodes, fell {fell[m].sum():2d} ({fell[m].mean() if m.any() else 0:.0%}); falls outside {fell[~m].sum()}")
    for thr in (-0.25, -0.35, -0.45):
        m = a[:, 2] < thr
        print(f"  min waist pitch cmd < {thr}: {m.sum():3d}, fell {fell[m].sum()} ({fell[m].mean() if m.any() else 0:.0%})")
    for thr in (-2.0, -2.3, -2.6):
        m = a[:, 3] < thr
        print(f"  min shoulder pitch cmd < {thr}: {m.sum():3d}, fell {fell[m].sum()} ({fell[m].mean() if m.any() else 0:.0%})")
    print(f"  medians kept/fell: centroid {np.median(a[~fell,1]):+.1f}/{np.median(a[fell,1]) if fell.any() else np.nan:+.1f}, "
          f"waist {np.median(a[~fell,2]):+.2f}/{np.median(a[fell,2]) if fell.any() else np.nan:+.2f}, shoulder {np.median(a[~fell,3]):+.2f}/{np.median(a[fell,3]) if fell.any() else np.nan:+.2f}")
