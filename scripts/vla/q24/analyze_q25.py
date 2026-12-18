"""Step 25 report: fixed layout and look-again (protocol in NOTES.md, Step 25). Reads output/vla/q25/<arm>_<seed>.json."""
import json
import math
import random
from collections import Counter
from pathlib import Path

R = Path(__file__).resolve().parents[3] / "output/vla/q25"
SEEDS = range(10400, 10404)
ARMS = ["edge_none", "edge_abstain", "edge_look", "fixed_none", "fixed_round", "fixed_look"]


def exact_p(w, l):
    n, k = w + l, min(w, l)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(arm):
    eps, looks = [], []
    for s in SEEDS:
        d = json.loads((R / f"{arm}_{s}.json").read_text())
        assert len(d["episodes"]) == 64 and d["summary"]["seed"] == s and d["summary"]["noise"]
        assert d["summary"]["layout"] == arm.split("_")[0], arm
        for e in d["episodes"]:
            e["_seed"] = s
        eps += d["episodes"]
        looks += d["summary"]["look"] or [None] * 64
    return eps, looks


def main():
    D = {a: load(a) for a in ARMS if all((R / f"{a}_{s}.json").exists() for s in SEEDS)}
    ref = D["edge_none"][0]
    for a, (E, _) in D.items():  # identical scenes: instruction, target, x positions (y differs only by layout)
        for x, y in zip(ref, E):
            assert x["instruction"] == y["instruction"] and x["target"] == y["target"]
            assert all(abs(x["pos"][k][0] - y["pos"][k][0]) < 1e-12 for k in x["pos"]), a
    out = ["| Arm | Both kept /128 | Both strict | Kept /256 | Strict | Wrong first lift | Abstained | Falls | Other object moved |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    both = {}
    for a, (E, L) in D.items():
        kept = [bool(e["success"]) for e in E]
        strict = [bool(e["success"]) and not bool(e["other_moved"]) for e in E]
        both[a] = [kept[i] and kept[i + 1] for i in range(0, len(E), 2)]
        bs = [strict[i] and strict[i + 1] for i in range(0, len(E), 2)]
        wrong = sum(e["first_lifted"] not in (-1, e["target"]) for e in E)
        abst = sum(1 for l in L if l and l["final"] == "abstain")
        out.append(f"| {a} | {sum(both[a])} | {sum(bs)} | {sum(kept)} ({100*sum(kept)/len(E):.1f}%) | {sum(strict)} | {wrong} | "
                   f"{abst} | {sum(bool(e['fell']) for e in E)} | {sum(bool(e['other_moved']) for e in E)} |")
    out.append("")
    for a in D:
        per = [sum(both[a][k * 32:(k + 1) * 32]) for k in range(len(SEEDS))]
        out.append(f"- {a} both kept per seed (of 32): {per}")
    out.append("")

    def cmp(a, b, label):
        if a not in D or b not in D:
            return
        w = sum(x and not y for x, y in zip(both[a], both[b]))
        l = sum(y and not x for x, y in zip(both[a], both[b]))
        rng = random.Random(0)
        n = len(both[a])
        diffs = sorted(sum(both[a][i] - both[b][i] for i in (rng.randrange(n) for _ in range(n))) / n for _ in range(4000))
        out.append(f"- **{label}** {a} vs {b}: both kept {sum(both[a])} vs {sum(both[b])} ({100*(sum(both[a])-sum(both[b]))/n:+.1f} pp), "
                   f"{w} wins / {l} losses, exact p = {exact_p(w, l):.3g}, layout bootstrap 95% "
                   f"{100*diffs[100]:+.1f} to {100*diffs[3899]:+.1f} pp")
    cmp("edge_look", "edge_none", "Primary 1")
    cmp("fixed_none", "fixed_round", "Primary 2")
    cmp("edge_abstain", "edge_none", "Secondary")
    cmp("edge_look", "edge_abstain", "Secondary")
    cmp("fixed_look", "fixed_none", "Secondary")
    cmp("fixed_none", "edge_none", "Layout effect")
    out.append("")
    for a in ("edge_abstain", "edge_look", "fixed_look"):
        if a not in D:
            continue
        E, L = D[a]
        trig = [(e, l) for e, l in zip(E, L) if l and l["trigger"]]
        tc = Counter(l["trigger"] for _, l in trig)
        line = f"- {a}: triggered {len(trig)}/256 {dict(tc)}"
        if a.endswith("look"):
            sec = Counter(len(l["second"]["scores"]) if isinstance(l["second"], dict) else str(l["second"]) for _, l in trig)
            turn = [l["turn_steps"] for _, l in trig if l["turn_steps"] is not None]
            right = sum(e["first_lifted"] == e["target"] for e, _ in trig)
            wrong = sum(e["first_lifted"] not in (-1, e["target"]) for e, _ in trig)
            line += (f"; second view candidates {dict(sec)}; turn {sum(turn)/max(1,len(turn))*0.02:.2f} s mean; after the look: "
                     f"correct first lift {right}, wrong {wrong}, kept {sum(bool(e['success']) for e, _ in trig)}, "
                     f"abstained {sum(l['final']=='abstain' for _, l in trig)}")
        else:
            line += f"; of those, edge_none kept {sum(bool(D['edge_none'][0][i]['success']) for i,(e,l) in enumerate(zip(E,L)) if l and l['trigger'])} and lifted the wrong object first in {sum(D['edge_none'][0][i]['first_lifted'] not in (-1, D['edge_none'][0][i]['target']) for i,(e,l) in enumerate(zip(E,L)) if l and l['trigger'])}"
        out.append(line)
    ts = {a: sorted(e["t_success"] for e in D[a][0] if e["success"] and e["t_success"] is not None) for a in D}
    out.append("- median time to success (s): " + ", ".join(f"{a} {v[len(v)//2]:.2f}" for a, v in ts.items() if v))
    txt = "\n".join(out)
    (R / "report.md").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
