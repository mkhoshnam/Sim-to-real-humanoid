"""Validate the full Step 14 run, then optionally publish just its results in NOTES.md."""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo
from statistics import mean

from report_v7 import paired, require, SEEDS, ROOT
from timing_v7 import OUT, inputs

MARK = "<!-- STEP14_RESULTS_PENDING -->"


def load(label, steps, samples):
    timing = json.loads((OUT / f"{label}_timing.json").read_text())
    require(timing == dict(steps=steps, ms=samples), f"{label} timing file changed")
    ticks = sorted(math.ceil(v / 40) for v in samples)
    episodes, failures, delays, changes = [], Counter(), [], []
    for seed in SEEDS:
        tag = f"{label}_s{seed}"
        data = json.loads((OUT / f"{tag}.json").read_text())
        s, eps = data["summary"], data["episodes"]
        v = s["vla"]
        log = (OUT / f"bridge_{tag}.log").read_text()
        require(f"denoising steps {steps}, action seed {140000+seed-8000}\n" in log
                and "/runs/v7\n" in log, f"wrong model or sampling settings in {tag}")
        require(s["seed"] == seed and len(eps) == s["num_envs"] == 64
                and [e["env"] for e in eps] == list(range(64)), tag)
        require(not (s["pair"] or s["noise"] or s["vla_img_noise"]) and s["hand_rate_limit"]
                and v["exec_h"] == 8 and v["blend"] == 0 and v["rtc"] == [0, 3]
                and v["delay_chunk_steps"] == min(ticks) and v["measured_steps"] == steps
                and Path(v["delay_samples"]).name == f"{label}_timing.json", tag)
        rng = random.Random(seed+31)
        expected = [rng.choice(ticks) for _ in range(v["queries"]-1)]
        require(len(expected) > 10 and v["delay_ticks"] == expected, f"delay mismatch in {tag}")
        require(sum(e["success"] for e in eps) == round(s["success_at_end"] * 64), tag)
        failures.update({k: round(n * 64) for k, n in s["outcome"]["never_placed_by"].items()})
        episodes.extend(eps)
        changes.append(v["command_change_p95_rad"])
        delays.extend(expected)
    require(sum(failures.values()) + sum(e["placed_ever"] for e in episodes) == len(episodes), label)
    return episodes, failures, mean(delays)*40, mean(changes)


def report():
    runs = {label: load(label, n, samples) for label, n, samples in inputs()}
    rows = ["#### Step 14 measured closed-loop results", "",
            "| Setting | End | Ever | Falls | Missed reach | Reached only | Lifted only | Wrong first | "
            "Success without other displacement | Mean delay ms | Δ command rad |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, (episodes, f, latency, change) in runs.items():
        paired(episodes, runs['d4'][0])  # verify scene layout and instruction identity across every arm
        end, ever, falls = [sum(e[k] for e in episodes) for k in ("success", "placed_ever", "fell")]
        clean = sum(e["success"] and not e["other_moved"] for e in episodes)
        rows.append(f"| {name} | {end}/192 ({100*end/192:.1f}%) | {ever} | {falls} | "
                    f"{f['not_reached']} | {f['reached_not_lifted']} | {f['lifted_not_placed']} | "
                    f"{f['lifted_wrong_object_first']} | {clean} | {latency:.1f} | {change:.4f} |")
    rows += ["", "Delay is the mean simulated reply age after startup. Δ command is the mean of three seed-level "
             "95th percentiles of the largest rate-limited joint target change per 20 ms tick. "
             "Other displacement means a distractor ended more than 3 cm from its start.", ""]
    for a,b in [("d2","d4"), ("d3","d4"), ("d1","d4"), ("stress2","stress4")]:
        w,l,z,p = paired(runs[a][0],runs[b][0])
        rows.append(f"- {a} versus {b} had {w} wins and {l} losses, {100*(w-l)/192:+.1f} points, "
                    f"paired z = {z:.2f}, exact two-sided p = {p:.4g}.")
        if a == "d2":
            decision = "passed" if z >= 1.96 else "did not pass"
    rows.extend(["", f"The primary d2 versus d4 comparison **{decision}** the improvement criterion. "
                 "The other comparisons are diagnostic. No automatic promotion or training.",
                 "", "Validated 18 batches on " + datetime.now(ZoneInfo("Europe/Berlin")).isoformat(timespec="minutes") + "."])
    return "\n".join(rows)


def publish(text, note=ROOT / "NOTES.md"):
    original = note.read_bytes()
    marker = MARK.encode()
    require(original.count(marker) == 1, "Missing or duplicate Step 14 marker, leaving notes intact")
    with NamedTemporaryFile(dir=note.parent, delete=False) as tmp:
        tmp.write(original.replace(marker, text.encode()))
    path = Path(tmp.name)
    try:
        path.chmod(note.stat().st_mode & 0o777)
        require(note.read_bytes() == original, "NOTES.md changed during reporting. Retry manually.")
        os.replace(path, note)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    text = report()
    print(text)
    if args.write:
        (OUT / "report.md").write_text(text + "\n")
        publish(text)
