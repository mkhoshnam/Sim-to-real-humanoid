"""Audit the archived Phase 2 files and paired outcomes. Reads only, no simulator imports."""
import json
import math
from collections import Counter

import eval_v19 as q


def read(model):
    chunks = [json.loads((q.OUT / f"v17world_s{s}_{model}.rows.json").read_text()) for s in q.SEEDS]
    return {k: sum([row[k] for row in chunks], []) for k in chunks[0]}


def exact(wins, losses):
    n = wins + losses
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses)+1)) / 2**n)


def main():
    root = q.OUT
    manifest = json.loads((root / "sha256.json").read_text())
    for f, h in manifest.items():
        if q.digest(f) != h:
            print("Source or checkpoint changed since the evaluation", f)
    for world in q.WORLDS:
        for model, path in q.MODELS.items():
            total, stages = Counter(), Counter()
            for s in q.SEEDS:
                stem = root / f"{world}_s{s}_{model}"
                files = [stem.with_suffix(".json")]
                if world == "v17world":
                    files.append(stem.with_suffix(".rows.json"))
                q.require([q.digest(f) for f in files] == json.loads(stem.with_suffix(".ok").read_text()), stem)
                row = json.loads(files[0].read_text())
                total.update({k: v[0] for k, v in q.counts(row, world, s, path).items()})
                stages.update({k: round(v*128) for k, v in row.get("failure_breakdown", {}).items()})
            if stages:
                q.require(sum(stages.values()) + total["success"] == 384, (world, model))
            print(world, model, dict(total), dict(stages))
    base = read("v17b")
    for model in ("v19a", "v19b"):
        a = read(model)
        q.require(base["cyl"] == a["cyl"] and base["lying"] == a["lying"], model)
        for i, shape in enumerate(q.SHAPES):
            mask = [t for t, c in enumerate(base["cyl"]) if (1+int(base["lying"][t]) if c else 0) == i]
            print(model, shape, len(mask))
            for field in ("succ", "dropped", "grasp_ever"):
                x = [int(a[field][t])-int(base[field][t]) for t in mask]
                w, l = x.count(1), x.count(-1)
                print(field, "added, removed", w, l, "paired p (descriptive)", round(exact(w, l), 5))
        print("Baseline-only drops by (candidate success-ever, baseline success-ever)",
              Counter((a["succ"][i], base["succ"][i]) for i in range(384)
                      if base["dropped"][i] and not a["dropped"][i]))
        print("Candidate-only drops", sum(y and not x for x, y in zip(base["dropped"], a["dropped"])))


if __name__ == "__main__":
    main()
