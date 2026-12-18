"""Summarise output/dev/q31a/<policy>_s*.json from post_place_mj.py (Step 31A, MuJoCo side)."""
import glob, json, sys
import numpy as np
for p in sys.argv[1:] or ("v17b", "v19c", "v19d"):
    rows, tot = [], dict(n=0, placed=0, late=0, fell=0, kept=0)
    for f in sorted(glob.glob(f"output/dev/q31a/{p}_s*.json")):
        r = json.load(open(f))
        for k, kk in (("n", "num_envs"), ("placed", "placed"), ("late", "fell_after_placing"), ("fell", "fell_total"), ("kept", "kept")):
            tot[k] += r[kk]
        rows += json.loads(str(np.load(f.replace(".json", ".npz"))["rows"]))
    c = np.array([x["cen_min"] for x in rows]); fl = np.array([x["fell"] for x in rows])
    print(p, tot, "| median lowest centroid %+.2f cm" % np.median(c),
          "|", " ".join(f"<{t:+d}: {(c < t).mean():.1%} ({fl[c < t].sum()} fell)" for t in (0, -2, -4, -6)))
