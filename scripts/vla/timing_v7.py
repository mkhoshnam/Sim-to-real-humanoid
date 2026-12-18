"""Generate the step sweep inputs from pooled uninstrumented TCP samples on two A40s."""
from pathlib import Path
import math
import json
import statistics

OUT = Path(__file__).resolve().parents[2] / "output/vla/step14"


def inputs():
    profs = [json.loads((OUT / f"profile{g}.json").read_text()) for g in (0, 1)]
    samples = {}
    for n in (4, 3, 2, 1):
        times = []
        for g, profile in enumerate(profs):
            rows = [r["ms"] for r in profile["samples"] if r["steps"] == n]
            if profile["gpu"] != g or len(rows) != 30 or not all(0 < r < 760 for r in rows):
                raise ValueError(f"Bad profile GPU {g}, {n} steps")
            times.extend(rows)
        samples[n] = times
        yield f"d{n}", n, times
    # Compare against the previous 8,9,10-tick load at a conservative integer speedup.
    saved = math.floor((statistics.median(samples[4]) - statistics.median(samples[2])) / 40)
    if not 0 <= saved < 8:
        raise ValueError("Check speed estimate")
    for n, delta in [(4, 0), (2, saved)]:
        yield f"stress{n}", n, [40 * (i-delta) for i in [8, 9, 10]]


if __name__ == "__main__":
    for name, n, times in inputs():
        path = OUT / f"{name}_timing.json"
        spec = dict(steps=n, ms=times)
        if path.exists() and json.loads(path.read_text()) != spec:
            raise RuntimeError(f"Refusing to overwrite {path}")
        path.write_text(json.dumps(spec, indent=2))
        print(name, "frozen steps", math.ceil(min(times) / 40))
