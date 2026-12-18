"""Read-only independent check of Step 28A2. Run from the project root. No simulator imports."""
from collections import Counter
import json
from pathlib import Path

import numpy as np


def view(record, cylinder):
    if not record:
        return 0, -1
    score = record["scores"][record["index"]]
    return len(record["scores"]), score if cylinder else 1 - score


def main():
    root = Path("output/vla/q28a2")
    arms = "look_raise look_raise_abs hold always hold_rank always_rank none".split()
    layouts, data, missing = {}, {}, Counter()
    for arm in arms:
        rows = []
        for seed in range(10900, 10908):
            for rep in range(3):
                j = json.loads((root / f"{arm}_{seed}_r{rep}.json").read_text())
                summary, eps = j["summary"], j["episodes"]
                timing = summary["timing_audit"]
                assert not any(timing["drive_pre"]) and not any(timing["releases_stale"])
                assert len(eps) == len(summary["look"]) == 64
                missing[arm] += all("pre_handoff_disp" not in e for e in eps)
                for i, (e, decision) in enumerate(zip(eps, summary["look"])):
                    layout = tuple(e[k] for k in ("objects", "plates", "pos", "target", "instruction"))
                    assert layouts.setdefault((seed, i), layout) == layout
                    if i % 2:
                        other = layouts[seed, i-1]
                        assert other[:3] == layout[:3] and other[3] != layout[3]
                    cyl = "cylinder" in e["instruction"].split()
                    assert cyl == (e["objects"][e["target"]]["kind"] == "cylinder")
                    why = {event.get("reason") for event in decision["events"]}
                    rows.append([e["success"], decision["trigger"] is not None, decision["final"] == "abstain",
                                 "second view contradicts noun" in why, "no fresh estimate after second view" in why,
                                 *view(decision["first"], cyl), *view(decision["second"], cyl), e["other_moved"]])
        data[arm] = np.asarray(rows).T.reshape(-1, 8, 3, 64)
    print("Missing displacement runs", missing)
    look, absolute, hold, always, hr, ar, none = data.values()
    tr = np.broadcast_to(look[1].sum(axis=1, keepdims=True) >= 2, look[1].shape)

    def both(x):
        return x[0, :, :, ::2] * x[0, :, :, 1::2]

    def interval(x, mask):
        # Resample whole layouts with both instructions and all repeats kept together.
        n = x.reshape(8, 3, 32, -1).sum(axis=(1, 3)).ravel()
        d = mask.reshape(8, 3, 32, -1).sum(axis=(1, 3)).ravel()
        idx = np.random.default_rng(0).integers(256, size=(10000, 256))
        bs = n[idx].sum(1) / d[idx].sum(1)
        return np.round(100 * np.array([n.sum()/d.sum(), *np.quantile(bs, [.025, .975])]), 2)

    for key, x in data.items():
        print(key, "both/768, triggered/282, other/1254, looks", int(both(x).sum()), int(x[0][tr].sum()),
              int(x[0][~tr].sum()), int(x[1].sum()))
    for key, a, b in [("V1", ar, hr), ("B1", look, none), ("C1", absolute, look)]:
        delta = both(a) - both(b)
        print(key, "both kept pp and separate bootstrap CI", interval(delta, np.ones_like(delta)))
    for label, mask in [("triggered", tr), ("untriggered", ~tr)]:
        diff = ar[0] - hr[0]
        print(label, "V1 kept pp", interval(diff * mask, mask))
        print(label, "legacy minus rank turn effect, kept pp", interval((always[0] - hold[0] - diff) * mask, mask))
    rejected = hr[3].astype(bool)
    singleton = rejected & (hr[5] == 1) & (hr[7] == 1)
    print("hold_rank rejection tuples (first n, second n, first passes 0.5, second passes 0.5)",
          Counter(zip(hr[5][rejected].astype(int).tolist(), hr[7][rejected].astype(int).tolist(),
                      (hr[6][rejected] >= .5).tolist(), (hr[8][rejected] >= .5).tolist())))
    for v in (6, 8):
        print("singleton rejection agreement median, max", np.quantile(hr[v][singleton], [.5, 1]))
    print("hold_rank untriggered abstain, contradict, no fresh estimate", hr[2:5, ~tr].sum(axis=1))
    print("triggered singleton rejections", (singleton & tr).sum())
    print("hold_rank vs always_rank other moved", hr[9].sum(), ar[9].sum())


if __name__ == "__main__":
    main()
