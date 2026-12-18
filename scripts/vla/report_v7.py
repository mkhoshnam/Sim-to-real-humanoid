"""Validate the paired Step 13 Isaac runs. Only --write publishes the completed results."""
import argparse
from collections import Counter
from datetime import datetime
import json
from math import sqrt
import os
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/vla"
MARKER = "<!-- STEP13_RESULTS_PENDING -->"
SEEDS = (8000, 8001, 8002)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(stem, rtc=None, delayed=True):
    episodes = []
    failures = Counter()
    timings = []
    for seed in SEEDS:
        path = OUT / f"{stem}_s{seed}.json"
        data = json.loads(path.read_text())
        s, eps = data["summary"], data["episodes"]
        v = s["vla"]
        require(s["seed"] == seed and len(eps) == s["num_envs"] == 64
                and [e["env"] for e in eps] == list(range(64)), path)
        require(not (s["pair"] or s["noise"] or s["vla_img_noise"]) and s["hand_rate_limit"]
                and v["exec_h"] == 8 and v["blend"] == 0 and v["rtc"] == rtc
                and v["delay_s"] == (0.32 if delayed else 0)
                and v["delay_jitter_s"] == (0.08 if delayed else 0), path)
        require(sum(e["success"] for e in eps) == round(s["success_at_end"] * 64), path)
        timings.append((v["queries"], v["delay_steps_mean"]))
        failures.update({k: round(n * 64) for k, n in s["outcome"]["never_placed_by"].items()})
        episodes.extend(eps)
    require(sum(failures.values()) + sum(e["placed_ever"] for e in episodes) == len(episodes), stem)
    return episodes, failures, timings


def paired(a, b):
    for x, y in zip(a, b, strict=True):
        require(all(x[k] == y[k] for k in ("env", "pos", "objects", "plates", "target", "target_plate",
                                         "instruction")), "layout or instruction mismatch")
    wins = sum(x["success"] and not y["success"] for x, y in zip(a, b))
    losses = sum(y["success"] and not x["success"] for x, y in zip(a, b))
    z = (wins - losses) / sqrt(max(1, wins + losses))
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    return wins, losses, z, p


def report():
    runs = {"v5 async": load("dl_async"), "v7 prefix": load("s13_v7prefix", [0, 3]),
            "v7 async": load("s13_v7async"), "v5 prefix": load("s13_v5prefix", [0, 3]),
            "v7 sync": load("s13_v7sync", delayed=False)}
    rows = ["#### Step 13 measured results", "",
            "| Condition | End | Ever | Lost | Falls | Missed reach | Reached only | Lifted only | Wrong first |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name, (episodes, f, timing) in runs.items():
        if name != "v7 sync":
            require(timing == runs["v5 async"][2], "query timing mismatch")
        end, ever, falls = [sum(e[k] for e in episodes) for k in ("success", "placed_ever", "fell")]
        if name == "v5 async":
            require(end == 55, "reference changed")
        rows.append(f"| {name} | {end}/192 ({100*end/192:.1f}%) | {ever} | {ever-end} | {falls} | "
                    f"{f['not_reached']} | {f['reached_not_lifted']} | {f['lifted_not_placed']} | "
                    f"{f['lifted_wrong_object_first']} |")
    rows += ["", "Falls include every stage. The last four columns count mutually exclusive failures among "
             "episodes that never succeeded and did not fall.", ""]
    primary = runs["v7 prefix"][0]
    for name in ("v5 async", "v7 async", "v5 prefix", "v7 sync"):
        w, l, z, p = paired(primary, runs[name][0])
        rows.append(f"- v7 prefix vs {name} had {w} wins and {l} losses on discordant episodes "
                    f"({100*(w-l)/192:+.1f} points, z = {z:.2f}, exact two-sided p = {p:.4g}).")
        if name == "v5 async":
            decision = "passed" if z >= 1.96 else "did not pass"
    rows.extend(["", f"The primary delayed comparison **{decision}** the Step 13 improvement criterion. "
                 "The other comparisons are diagnostic. No automatic promotion or subsequent training.",
                 "", "Generated from the 15 validated result files on "
                 + datetime.now(ZoneInfo("Europe/Berlin")).isoformat(timespec="minutes") + "."])
    return "\n".join(rows)


def publish(text, note=ROOT / "NOTES.md"):
    # Replace only the pending section. Reject stale or ambiguous markers on retries.
    original = note.read_bytes()
    marker = MARKER.encode()
    require(original.count(marker) == 1, "Missing or ambiguous Step 13 marker. Leave notes intact.")
    with tempfile.NamedTemporaryFile(dir=note.parent, delete=False) as tmp:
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
        (OUT / "step13_report.md").write_text(text + "\n")
        publish(text)
