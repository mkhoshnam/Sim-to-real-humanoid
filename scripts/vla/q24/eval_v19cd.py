"""Step 30 Phase 3. Reuse the frozen V19 rollout and score readers in a separate directory."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import time

import eval_v19 as q
from train_v19cd import ARMS

BASE = Path("output/dev/v19cd")
FRESH = tuple(range(19301, 19307))
KEYS = ("v17b", "v19c", "v19d")


def configure():
    paths = {"v17b": q.MODELS["v17b"]}
    for arm, (name, _) in ARMS.items():
        run, = q.ROOT.glob("*_" + name)
        paths[arm] = run / "model_6199.pt"
    q.MODELS = paths
    q.OUT = BASE / "screen"


def wait_for_training():
    q.log("WAIT for pp_v19c and pp_v19d")
    for arm in ARMS:
        flag = BASE / f"{arm}.exit"
        while not flag.exists():
            if subprocess.run(["tmux", "has-session", "-t", "=pp_" + arm],
                              stderr=subprocess.DEVNULL).returncode:
                q.require(flag.exists(), f"{arm} disappeared without exit status")
                break
            time.sleep(30)
        q.require(flag.read_text().strip() == "0" and "TRAIN_COMPLETE" in (BASE / f"{arm}.log").read_text(),
                  f"{arm} training failed")


def run_group(spec):
    world, seed, index = spec
    gpu = (index + list(q.WORLDS).index(world)) % 2
    shift = index % 3
    order = KEYS[shift:] + KEYS[:shift]
    return {m: q.job(gpu, world, seed, m) for m in order}


def paired(seeds, batches):
    # Per-index checks and descriptive win/loss counts after simulation has exited.
    wins = {key: [0, 0] for key in q.SHAPES}
    for seed, batch in zip(seeds, batches, strict=True):
        data = {}
        for m in KEYS:
            row = json.loads((q.OUT / f"v17world_s{seed}_{m}.rows.json").read_text())
            q.require(all(len(v) == 128 for v in row.values()), (m, seed))
            data[m] = row
            for flag in ("cyl", "lying"):
                q.require(row[flag] == data["v17b"][flag], ("unmatched", seed, m, flag))
            for metric, field in (("success", "succ"), ("fell", "fell"), ("dropped_off_table", "dropped"),
                                  ("grasp_ever", "grasp_ever")):
                q.require(sum(row[field]) == batch[m][metric][0], (seed, m, metric))
        for idx, shape in enumerate(q.SHAPES):
            ids = [i for i, cyl in enumerate(data["v17b"]["cyl"])
                   if (1 + int(data["v17b"]["lying"][i]) if cyl else 0) == idx]
            for m in KEYS:
                q.require((sum(data[m]["succ"][i] for i in ids), len(ids)) == batch[m]["succ_" + shape],
                          (seed, m, shape))
            for i in ids:
                diff = int(data["v19c"]["succ"][i]) - int(data["v19d"]["succ"][i])
                if diff:
                    wins[shape][int(diff < 0)] += 1
    return wins


def summarize(world, seeds, batches):
    screen = seeds == q.SEEDS
    lines = [f"## {world} · seeds {seeds[0]}–{seeds[-1]}", "",
             "| Metric | v17b | V19c | V19d | C − base pp | D − base pp | C − D pp |",
             "|---|---|---|---|---|---|---|"]
    diffs = {m: {} for m in KEYS}
    for metric in batches[0]["v17b"]:
        cells, rates = [], []
        for model in KEYS:
            num, den = map(sum, zip(*(b[model][metric] for b in batches)))
            rate = Fraction(num, den)
            rates.append(rate)
            diffs[model][metric] = rate - rates[0]
            cells.append(f"{num}/{den} ({100*float(rate):.2f}%)")
        b, c, d = rates
        cells.extend(f"{100*float(x):+.2f}" for x in (c-b, d-b, c-d))
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    lines.append("")
    if world == "v17world":
        if screen:
            for m in KEYS[1:]:
                result = "PASS shape screen only" if q.passes(diffs[m]) else "STOP at 800"
                lines.append(f"- **{m}** {result}")
        else:
            lines.append("Independent diagnostic only. This table cannot reverse a failed screen.")
        lines.append("")
        for shape, (won, lost) in paired(seeds, batches).items():
            lines.append(f"- {shape} C-only / D-only successes {won} / {lost}")
        lines.append("")
    return lines


def sources():
    paths = [Path(__file__), Path(q.__file__), Path(__file__).with_name("train_v19cd.py"),
             Path(q.V17), Path(q.PUSH), *sorted(Path("src/g1pp").rglob("*.py"))]
    paths.extend(p.parent / "params" / f for p in list(q.MODELS.values())[1:] for f in ("env.yaml", "agent.yaml"))
    return {str(p): q.digest(p) for p in paths}


def queue():
    configure()
    q.OUT.mkdir(parents=True, exist_ok=True)
    with (q.OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = sources()
        q.require(q.checkpoint(q.MODELS["v17b"]) == q.BASE, "v17b hash")
        for arm in ARMS:
            q.checkpoint(q.MODELS[arm].with_name("model_5400.pt"))
        q.log("PREFLIGHT PASS", q.MODELS)
        wait_for_training()
        q.require(before == sources(), "training/evaluation source drift")
        hashes = {**before, **{str(p): q.checkpoint(p) for p in q.MODELS.values()}}
        q.require(hashes[str(q.MODELS["v17b"])] == q.BASE, "baseline changed")
        manifest = q.OUT / "sha256.json"
        if manifest.exists():
            q.require(json.loads(manifest.read_text()) == hashes, "changed evaluation manifest")
        else:
            manifest.write_text(json.dumps(hashes, indent=2))
        report = ["# Step 30 Phase 3 · MuJoCo", "",
                  "Pooled success-ever. Pusher worlds also report success at end. D is the continuation control.",
                  "The gate uses unrounded differences on the original v17world seeds only.",
                  "Standing > +5 pp, blocks ≥ −3 pp, falls ≤ +2 pp. Review pushers separately.", ""]
        plan = [(w, q.SEEDS) for w in q.WORLDS] + [("v17world", FRESH)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for world, seeds in plan:
                batches = []
                jobs = [(world, s, i) for i, s in enumerate(seeds)]
                for i in range(0, len(jobs), 2):
                    batches.extend(pool.map(run_group, jobs[i:i+2]))
                report.extend(summarize(world, seeds, batches))
        q.require(all(q.digest(p) == h for p, h in hashes.items()), "sources or checkpoints changed")
        report.append("Stop for review. No automatic promotion, export, or Isaac run.")
        tmp = q.OUT / "report.pending"
        tmp.write_text("\n".join(report) + "\n")
        tmp.replace(q.OUT / "report.md")
        q.log("SCREEN_DONE", q.OUT / "report.md")


if __name__ == "__main__":
    if sys.argv[1:] != ["--queue"]:
        raise SystemExit("use --queue")
    try:
        queue()
    except Exception:
        q.log("FAILED see traceback")
        raise
