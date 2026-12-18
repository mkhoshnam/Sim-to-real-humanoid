import json, sys, numpy as np
from math import comb
sys.path.insert(0, 'scripts/vla/q24')
import analyze_q30i as A
R = A.R
def load(arm, s):
    j = json.loads((R / f"{arm}_{s}_r0.json").read_text()); z = np.load(R / f"{arm}_{s}_r0_trace.npz")
    m = A.mech(j, z); k = np.array([e["success"] for e in j["episodes"]], float)
    return m, k
def binom_p(a, b):
    n = a + b; k = min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
for rule in ("lr", "lra"):
    tb, tc, kb, kc, kinds = [], [], [], [], []
    for s in A.SEEDS:
        mb, k_b = load(f"v17b_{rule}", s); mc, k_c = load(f"v19c_{rule}", s)
        tb.append(mb["tip"]); tc.append(mc["tip"]); kb.append(k_b); kc.append(k_c); kinds.append(mb["kind"])
    tb, tc, kb, kc, kinds = map(np.concatenate, (tb, tc, kb, kc, kinds))
    ok = ~np.isnan(tb) & ~np.isnan(tc)
    a = int(((tb == 1) & (tc == 0) & ok).sum()); b = int(((tb == 0) & (tc == 1) & ok).sum())
    print(f"{rule}: early tip, paired requests n={ok.sum()}: v17b-only {a}, v19c-only {b}, exact p={binom_p(a, b):.4f}")
    for nm, t, k in (("v17b", tb, kb), ("v19c", tc, kc)):
        v = ~np.isnan(t)
        print(f"  {nm}: kept given early tip {k[v & (t == 1)].mean():.1%} (n={(v & (t == 1)).sum()}), "
              f"kept given no tip {k[v & (t == 0)].mean():.1%} (n={(v & (t == 0)).sum()})")
    small = np.array([("70mm" not in x and "58mm" not in x) for x in kinds])
    a2 = int(((tb == 1) & (tc == 0) & ok & small).sum()); b2 = int(((tb == 0) & (tc == 1) & ok & small).sum())
    print(f"  objects <=52 mm: v17b-only {a2}, v19c-only {b2}, p={binom_p(a2, b2):.4f}")
