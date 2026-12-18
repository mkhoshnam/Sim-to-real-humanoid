"""Step 30 paired MuJoCo screen. Run from project root on Denver with --check or --queue."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from fractions import Fraction

ROOT = Path("logs/rsl_rl/g1_pick_place")
OUT = Path("output/dev/v19/screen")
BASE = "737718909fc3d37d5e692c1290c9e46c9c325271a063c12e33e7cd3bddfe1ef0"
MODELS = {
    "v17b": ROOT / "2026-12-11_21-42-35_v17b_real/model_5400.pt",
    "v19a": ROOT / "2026-12-16_15-55-23_v19a_topple_contact/model_6199.pt",
    "v19b": ROOT / "2026-12-16_15-56-53_v19b_topple/model_6199.pt",
}
WORLDS = {"v17world": 4, "L4": 4, "L0": 0}
SEEDS = (1, 2, 3)
SHAPES = ("box", "cyl_standing", "cyl_lying")
V17 = "scripts/dev/check_v17.py"
PUSH = "scripts/dev/check_pusher.py"


def log(*msg):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), *msg, flush=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checkpoint(path):
    import torch
    data = torch.load(path, map_location="cpu", weights_only=True)
    require(data["iter"] == int(path.stem.split("_")[1]), path)
    actor = data["actor_state_dict"]
    require(actor["mlp.0.weight"].shape[1] == 63, path)
    require(all(torch.isfinite(v).all() for v in actor.values()), path)
    return digest(path)


def counts(row, world, seed, path):
    require((row["level"], row["seed"], row["num_envs"]) == (WORLDS[world], seed, 128), path)
    require(Path(row.get("run", "")) / row["checkpoint"] == path, path)
    sizes = dict(success=128, fell=128)
    if world == "v17world":
        require(row["realism"] and row["nonfinite_eps"] == 0, path)
        sizes.update(dropped_off_table=128, grasp_ever=128)
        sizes.update({"succ_" + k: row["n_" + k] for k in SHAPES})
        require(sum(row["n_" + k] for k in SHAPES) == 128, path)
    else:
        sizes.update(success_at_end=128, grasped=128, lifted=128)
    result = {}
    for k, n in sizes.items():
        value = row[k] * n
        require(n > 0 and 0 <= value <= n and math.isclose(value, round(value), abs_tol=1e-4), (path, k))
        result[k] = (round(value), n)
    if world == "v17world":
        require(sum(result["succ_" + k][0] for k in SHAPES) == result["success"][0], path)
    return result


def passes(delta):
    return (delta["succ_cyl_standing"] > Fraction(5, 100)
            and delta["succ_box"] >= -Fraction(3, 100) and delta["fell"] <= Fraction(2, 100))


def check():
    require(checkpoint(MODELS["v17b"]) == BASE, "v17b checksum")
    for path in list(MODELS.values())[1:]:
        checkpoint(path.with_name("model_5400.pt"))
    for world in WORLDS:
        for seed in SEEDS:
            path = Path(f"output/dev/gru/final/v17b5400_{world}_s{seed}.json")
            counts(json.loads(path.read_text()), world, seed, MODELS["v17b"])
    edge = dict(succ_box=Fraction(-3, 100), fell=Fraction(2, 100))
    require(not passes(dict(edge, succ_cyl_standing=Fraction(5, 100))), "strict cutoff")
    require(passes(dict(edge, succ_cyl_standing=Fraction(6, 100))), "inclusive cutoffs")
    log("PASS preflight, three actor files, nine archived result schemas and cutoff boundaries. No rollout.")


def score_only():
    # Execute the existing evaluator unchanged. Save extra rows only after its entire rollout.
    dest = Path(sys.argv[2])
    sys.argv = [V17, *sys.argv[3:]]
    state = runpy.run_path(V17, run_name="__main__")
    fields = ("cyl", "lying", "succ", "grasp_ever", "fell", "dropped")
    dest.write_text(json.dumps({k: state[k].cpu().tolist() for k in fields}))


def idle(gpu):
    cmd = ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader"]
    return not subprocess.check_output(cmd, text=True).strip()


def job(gpu, world, seed, model):
    key = f"{world}_s{seed}_{model}"
    path = MODELS[model]
    target = OUT / (key + ".json")
    rows = OUT / (key + ".rows.json")
    stamp = OUT / (key + ".ok")
    files = [target, rows] if world == "v17world" else [target]
    if not stamp.exists():
        while not idle(gpu):
            log(key, "waiting for idle GPU", gpu)
            time.sleep(60)
        entry = [__file__, "--score-only", str(rows)] if world == "v17world" else [PUSH]
        tmp = target.with_suffix(".pending")
        cmd = [sys.executable, "-B", *entry, "--run", str(path.parent), "--checkpoint", path.name,
               "--seed", str(seed), "--num_envs", "128", "--level", str(WORLDS[world]), "--out", str(tmp)]
        log("START", key, "GPU", gpu)
        with (OUT / (key + ".log")).open("a") as out:
            print(cmd, file=out, flush=True)
            subprocess.run(cmd, check=True, stdout=out, stderr=subprocess.STDOUT,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE="1"))
        tmp.replace(target)
    result = counts(json.loads(target.read_text()), world, seed, path)
    hashes = [digest(f) for f in files]
    if stamp.exists():
        require(json.loads(stamp.read_text()) == hashes, key)
    else:
        stamp.write_text(json.dumps(hashes))
    log("VALID", key, result["success"])
    return result


def group(world, seed):
    # Each seed uses the same physical GPU for all three models. Rotate who goes first.
    names = list(MODELS)
    gpu = (seed - 1 + list(WORLDS).index(world)) % 2
    batch = {m: job(gpu, world, seed, m) for m in names[seed-1:] + names[:seed-1]}
    if world == "v17world":
        masks = []
        for m in names:
            rows = json.loads((OUT / f"{world}_s{seed}_{m}.rows.json").read_text())
            require(all(len(v) == 128 for v in rows.values()), m)
            masks.append(list(zip(rows["cyl"], rows["lying"])))
            for idx, shape in enumerate(SHAPES):
                take = [i for i, (c, l) in enumerate(masks[-1]) if (1 + int(l) if c else 0) == idx]
                require((sum(rows["succ"][i] for i in take), len(take)) == batch[m]["succ_" + shape], m)
        require(masks[0] == masks[1] == masks[2], f"unmatched spawn shapes seed {seed}")
    return batch


def report(batches):
    lines = ["# Step 30 MuJoCo screening", "", "Counts pooled over seeds 1–3. Deltas in percentage points vs v17b.",
             "Success means ever successful. Only the pusher checks also record success at end.", ""]
    for world, batch in batches.items():
        lines += [f"## {world}", "", "| Metric | v17b | V19a | V19b |", "|---|---|---|---|"]
        diffs = {m: {} for m in MODELS}
        for metric in batch[0]["v17b"]:
            cells = []
            for model in MODELS:
                num, den = map(sum, zip(*(b[model][metric] for b in batch)))
                rate = Fraction(num, den)
                if model == "v17b":
                    ref = rate
                diffs[model][metric] = rate - ref
                delta = "" if model == "v17b" else f" ({100*float(rate-ref):+.2f})"
                cells.append(f"{num}/{den} = {100*float(rate):.2f}%{delta}")
            lines.append(f"| {metric} | " + " | ".join(cells) + " |")
        lines.append("")
        if world == "v17world":
            for model in ("v19a", "v19b"):
                verdict = "PASS shape screen only" if passes(diffs[model]) else "STOP at 800"
                lines.append(f"- **{model}** {verdict}")
            lines += ["", "Standing > +5 pp, blocks ≥ −3 pp, falls ≤ +2 pp. No rounding before decisions.", ""]
    lines += ["Review L4 and L0 regressions before any export. No autonomous promotion or Isaac launch."]
    tmp = OUT / "report.pending"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT / "report.md")


def queue():
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check()
        log("WAIT for pp_v19 completion and both model_6199.pt files")
        while "V19_DONE" not in (OUT.parent / "queue.log").read_text():
            if subprocess.run(["tmux", "has-session", "-t", "=pp_v19"], stderr=subprocess.DEVNULL).returncode:
                require("V19_DONE" in (OUT.parent / "queue.log").read_text(), "trainer ended without completion")
                break
            time.sleep(30)
        weights = {str(p): checkpoint(p) for p in MODELS.values()}
        require(weights[str(MODELS["v17b"])] == BASE, "v17b changed")
        sources = [Path(V17), Path(PUSH), Path(__file__), *sorted(Path("src/g1pp").rglob("*.py"))]
        hashes = {**weights, **{str(p): digest(p) for p in sources}}
        manifest = OUT / "sha256.json"
        if manifest.exists():
            require(json.loads(manifest.read_text()) == hashes, "sources or models changed since screen began")
        else:
            manifest.write_text(json.dumps(hashes, indent=2))
        results = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            for world in WORLDS:
                # Seeds 1 and 3 share a GPU. Finish the first pair before the last seed.
                results[world] = list(pool.map(lambda seed: group(world, seed), SEEDS[:2]))
                results[world].append(group(world, SEEDS[2]))
        require(all(digest(p) == h for p, h in hashes.items()), "sources or weights changed during screen")
        report(results)
        log("SCREEN_DONE", OUT / "report.md")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif sys.argv[1:] == ["--queue"]:
        try:
            queue()
        except Exception:
            log("FAILED see traceback")
            raise
    elif sys.argv[1:2] == ["--score-only"]:
        score_only()
    else:
        raise SystemExit("use --check or --queue")
