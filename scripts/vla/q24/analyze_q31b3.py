"""Step 31B.3 offline scoring. No policy imports, training, or simulator calls.

Run from repository root with .venv/bin/python -B scripts/vla/q24/analyze_q31b3.py
and append --startup for the two-device startup comparison. Input poses and
contact flags are evaluator-only. Use the same 599 samples in both simulators.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

RUN = Path("output/vla/q31b2/runs")
OUT = Path("output/vla/q31b3")
GEOMS = ("cyl46x58", "cyl46x70", "cyl54x58", "cyl54x70", "box46x46x70", "box54x54x58")
STAGES = ("no_lift", "no_entry", "entry_lost", "stable")
N, END = 128, 599  # final MuJoCo sample can contain a reset pose
DT = .02


def norm(v):
    return np.linalg.norm(v, axis=-1)


def med(v):
    return float(np.median(v)) if len(v) else None


def first(mask):
    return np.where(mask.any(0), mask.argmax(0), len(mask))


def contact(d, engine):
    if engine == "mj":
        return d["c_thumb"] | d["c_fing"] | d["c_palm"]
    return (d["hand_force"] > 1).any(-1)


def finish(pos, dg, plate_xy, table, reaches_end, lift, radius):
    """Stable finish proxy. A moved plate cannot be recovered from these recordings."""
    distance = norm(pos[..., :2] - plate_xy)
    inside = distance < radius
    entry = (inside & np.maximum.accumulate(lift, axis=0)).any(0)
    # 11 samples span 200 ms at 50 Hz.
    settled = norm(pos[-11:] - pos[-1]).max(0) <= .005
    height = pos[-1, :, 2] - table
    stable = (entry & reaches_end & inside[-1] & (dg[-1] > .08) & settled
              & (height >= .01) & (height <= .065))
    return entry, stable


def score(d, engine, plate_xy):
    alive = d["alive"]
    assert alive.shape == (600, N) and not (alive[1:] & ~alive[:-1]).any()
    # Isaac records the terminal pose, MuJoCo's terminal pose is the next spawn.
    steps = np.minimum(alive.sum(0) - int(engine == "mj"), END)
    tick = np.arange(END)[:, None]
    live = tick < steps
    complete = alive[-1] & ~d["fell"]
    pos, dg = d["obj_pos"][:END], d["d_g"][:END]
    assert np.isfinite(pos[live]).all() and np.isfinite(dg[live]).all()
    rise = (pos[..., 2] - pos[0, :, 2] > .03) & live
    lift = rise & (dg < .06)
    t = first(lift)
    ok = t < END
    table = d["table_h"]
    result = {"rise": rise.any(0), "lift": ok, "native": d["kept"], "fall": d["fell"],
              "ended": ~complete}
    for rad in (3, 4, 5):
        entry, stable = finish(pos, dg, plate_xy, table, complete, lift, rad / 100)
        result[f"stable{rad}"] = stable
        if rad == 4:
            result.update(no_lift=~ok, no_entry=ok & ~entry, entry_lost=entry & ~stable, stable=stable)
            # Was the object briefly stationary with hand withdrawn at the goal, then lost?
            dist = norm(pos[..., :2] - plate_xy)
            h = pos[..., 2] - table
            near = live & (tick >= t) & (dist < .04) & (dg > .08) & (h >= .01) & (h <= .065)
            still = np.zeros_like(near)
            still[1:] = norm(np.diff(pos, axis=0)) < .001
            run = np.lib.stride_tricks.sliding_window_view(near & still, 10, axis=0).all(-1)
            result["brief_then_lost"] = run.any(0) & ~stable
            result["no_withdrawn_sample"] = entry & ~stable & ~near.any(0)
            result["withdrawn_then_lost"] = entry & ~stable & near.any(0)
            result["departed"] = result["withdrawn_then_lost"] & complete & (dist[-1] >= .04)
            # First separation before ever entering the goal. This includes deliberate releases.
            before = (tick >= t) & (tick < first((tick >= t) & live & (dist < .04))) & live
            result["separated"] = (before & (dg > .08)).any(0) & result["no_entry"]
    assert np.all(sum(result[s].astype(int) for s in STAGES) == 1)
    q = d["obj_quat"][:END]
    cosine = np.clip(1 - 2 * (q[..., 1]**2 + q[..., 2]**2), -1, 1)
    tilt = np.degrees(np.arccos(cosine))
    # Exploratory distinction between an upside-down but vertical object and a sideways one.
    # No claim about rolling or slip can be made from orientation alone.
    sideways = np.abs(cosine) < .5
    result["side_at_lift"] = (sideways & (tick == t)).any(0)
    result["side_at_entry"] = (sideways & (tick == first(
        (tick >= t) & live & (norm(pos[..., :2] - plate_xy) < .04)))).any(0)
    result["tip"] = ((tilt > 30) & (tick < first(rise)) & live).any(0)
    tc = first(contact(d, engine)[:END] & live)
    idx = np.arange(N)
    for label, when in [("touch", tc), ("lift", t), ("plus100", t + 5)]:
        k = np.minimum(when, END - 1)
        links = d["tips"][k, idx]
        finger = links[:, 1:3].mean(1)
        thumb = links[:, 0]
        pinch = (thumb + finger) / 2
        fields = {
            "span_mm": norm(thumb - finger) * 1000,
            "offset_mm": norm((pinch - pos[k, idx])[:, :2]) * 1000,
            "err_rad": norm(d["hand_tgt"][k, idx] - d["hand_q"][k, idx]),
            "angle_deg": tilt[k, idx],
            "pinch_z_mm": 1000 * (pinch[:, 2] - table),
            "dg_mm": 1000 * dg[k, idx],
        }
        for name, value in fields.items():
            result[f"{label}_{name}"] = np.where(when < steps, value, np.nan)
    return result


def read_trace(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files if k != "contact_bodies"}


def gaps(a, b, ea, eb):
    """Per-layout differences at shared times, only until first measured contact."""
    ta, tb = first(contact(a, ea)), first(contact(b, eb))
    tc = np.minimum(ta, tb)
    gaps_by_time = {}
    for key, step in [("tick1", 0), ("tick2", 1), ("tick5", 4), ("tick10", 9),
                      ("tick20", 19), ("minus500ms", tc - 25), ("minus100ms", tc - 5)]:
        k = np.broadcast_to(step, (N,))
        use = (k >= 0) & (k < tc) & (k < min(len(a["alive"]), len(b["alive"])))
        if key.startswith("minus"):
            use &= tc < min(len(a["alive"]), len(b["alive"]))
        ix = np.where(use)[0]
        ix = ix[a["alive"][k[ix], ix] & b["alive"][k[ix], ix]]
        slot = (k[ix], ix)
        wa, wb = a["tips"][slot][:, 3], b["tips"][slot][:, 3]
        ra, rb = a["root_pos"][slot], b["root_pos"][slot]
        oa, ob = a["obs"][slot], b["obs"][slot]
        both = (oa[:, 53] > .5) & (ob[:, 53] > .5)
        gaps_by_time[key] = dict(n=len(ix), wrist_mm=med(1000 * norm(wa-wb)),
            relative_mm=med(1000 * norm((wa-ra)-(wb-rb))), root_mm=med(1000 * norm(ra-rb)),
            joint_max_rad=med(np.abs(oa[:, :17]-ob[:, :17]).max(1)),
            last_action_l2=med(norm(oa[:, 40:50]-ob[:, 40:50])),
            camera_both=int(both.sum()), camera_mm=med(1000 * norm(oa[both, 50:53]-ob[both, 50:53])))
    return gaps_by_time


def read_run(engine, tag, rep):
    folder = RUN / "rep" if rep else RUN
    return read_trace(folder / f"{engine}_{tag}_trace.npz")


def check_starts():
    ref = None
    files = sorted(RUN.rglob("mj_*_s1_init.npz"))
    if len(files) != 24:
        raise ValueError(f"Expected 24 matched MuJoCo starts, found {len(files)}")
    for file in files:
        with np.load(file) as z:
            start = {k: z[k] for k in z.files}
        # Different height requires a different vertical spawn coordinate.
        start["init_cube_pos"] = start["init_cube_pos"][:, :2]
        if ref is None:
            ref = start
        for key in ref:
            np.testing.assert_allclose(start[key], ref[key], rtol=0, atol=1e-5, err_msg=str(file))
    return ref["init_plate_pos"][:, :2]


def bootstrap(delta, ids):
    # First average repeats and heights per layout, then resample whole layouts.
    assert delta.shape == (N,)
    x = delta * 100
    return [round(float(z), 3) for z in [x.mean(), *np.percentile(x[ids].mean(1), [2.5, 97.5])]]


def summarize(data):
    ids = np.random.default_rng(31203).integers(0, N, (20000, N))
    results = {}
    for engine in ("mj", "is"):
        for pol in ("v17b", "v19c"):
            cells = data[engine, pol]

            def avg(prefix, key):
                rows = [r[key] for g, runs in cells.items() if g.startswith(prefix) for r in runs]
                return np.mean(rows, axis=0)

            def delta(key):
                return avg("cyl54", key) - avg("cyl46", key)

            diff = {k: bootstrap(delta(k), ids) for k in
                    ("stable", "stable3", "stable5", "lift", "tip", "native", "no_entry", "entry_lost")}
            post = delta("stable") - delta("lift")
            diff["after_lift"] = bootstrap(post, ids)
            diff["after_minus_acquisition"] = bootstrap(post - delta("lift"), ids)
            for suffix in ("no_withdrawn_sample", "withdrawn_then_lost", "departed", "brief_then_lost"):
                diff[suffix] = bootstrap(delta(suffix), ids)
            results[f"{engine}_{pol}"] = diff
    return results


def startup():
    tag = "v17b_cyl46x70_s1"
    m = [read_run("mj", tag, rep) for rep in (0, 1)]
    runs = {}
    dist = {}
    for gpu in (0, 1):
        for arm in ("default", "encoder"):
            name = f"q31b3_{arm}_g{gpu}"
            x = read_trace(OUT / "start" / f"{name}.npz")
            meta = json.loads(Path(f"output/isaac/{name}.json").read_text())
            assert bool(meta.get("start_arm_from_encoder")) == (arm == "encoder")
            assert x["alive"].shape == (50, N)
            runs[name] = gaps(m[gpu], x, "mj", "is")
            dist[arm, gpu] = 1000 * norm(x["tips"][0, :, 3] - m[gpu]["tips"][0, :, 3])
    both = {a: np.mean([dist[a, i] for i in (0, 1)], axis=0) for a in ("default", "encoder")}
    medians = {a: med(v) for a, v in both.items()}
    passed = medians["encoder"] <= .5 * medians["default"] and all(
        med(dist["encoder", i]) < med(dist["default", i]) for i in (0, 1))
    return dict(first_tick_mm=medians, passed=passed, by_run=runs)


def render(data, diff, divergence, check):
    lines = ["# Step 31B.3 · Offline geometry and retention audit", "",
             "All assigned trials are included. Each row pools repeats on the same 128 starts. "
             "Stable finish is relative to the original plate centre. Native kept follows each engine's own rules. "
             "These single-object trials do not measure paired instruction success.", "",
             "| Policy | Engine | Shape | N | No lift | Lift without entry | Entry then lost | Stable | Native kept | Early tip |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (eng, pol), groups in data.items():
        for shape, runs in groups.items():
            counts = [str(sum(int(r[k].sum()) for r in runs)) for k in (*STAGES, "native", "tip")]
            lines.append(f"| {pol} | {eng} | {shape} | {N*len(runs)} | " + " | ".join(counts) + " |")
    lines += ["", "## Diameter comparison", "",
              "Percentage points for 54 minus 46 mm with 95% paired layout intervals. "
              "After lift is the stable-finish difference minus the lift difference. "
              "It quantifies the net change in later losses across all attempts. "
              "Only the algebraic decomposition is exact. It cannot identify a causal effect of improving a grasp.",
              "", "| Engine and policy | Measure | Difference | Interval |", "|---|---|---:|---|"]
    for name, counts in diff.items():
        for metric, (effect, lo, hi) in counts.items():
            lines.append(f"| {name} | {metric} | {effect:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines += ["", "## Hand geometry at first contact and 100 ms after lift", "",
              "Medians for v17b, pooled over heights and repeats. Link origins give a spacing proxy. "
              "The baseline for angle is upright. Samples 100 ms after lift require a live observation then. "
              "Hand error is the Euclidean norm of seven joint errors in radians.",
              "", "| Engine | Width | Instant | n | Thumb to fingers mm | XY offset mm | Joint error rad | Angle ° | Hand distance mm |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for eng in ("mj", "is"):
        for w in ("46", "54"):
            for event in ("touch", "lift", "plus100"):
                values = []
                for metric in ("span_mm", "offset_mm", "err_rad", "angle_deg", "dg_mm"):
                    arr = np.concatenate([r[f"{event}_{metric}"] for g, runs in data[eng, "v17b"].items()
                                          if g.startswith("cyl"+w) for r in runs])
                    values.append(f"{np.nanmedian(arr):.3f}")
                lines.append(f"| {eng} | {w} | {event} | {np.isfinite(arr).sum()} | " + " | ".join(values) + " |")
    lines += ["", "## Exploratory breakdown of losses after entry", "",
              "Withdrawal sample means a hand distance over 8 cm, centre height 10–65 mm and XY error under 4 cm "
              "after lift. Entry may have occurred while still in the air. Of the two loss categories, only "
              "the second contains evidence of withdrawal near the goal. Departed counts survivors in the second "
              "group finishing outside 4 cm. Sideways means the object's axis is within 30° of horizontal.",
              "", "| Engine | Width | Lifted | Sideways at lift | Entered | Sideways at entry | Never withdrawn low at goal, lost | Withdrawn low then lost | Of those, departed |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for engine in ("mj", "is"):
        for width in ("46", "54"):
            cells = [r for g, runs in data[engine, "v17b"].items() if g.startswith("cyl"+width) for r in runs]
            count = {k: sum(int(c[k].sum()) for c in cells) for k in
                     ("lift","side_at_lift","stable","entry_lost","side_at_entry","no_withdrawn_sample",
                      "withdrawn_then_lost","departed")}
            assert count["entry_lost"] == count["no_withdrawn_sample"] + count["withdrawn_then_lost"]
            lines.append(f"| {engine} | {width} | {count['lift']} | {count['side_at_lift']} | "
                         f"{count['stable']+count['entry_lost']} | {count['side_at_entry']} | "
                         f"{count['no_withdrawn_sample']} | {count['withdrawn_then_lost']} | {count['departed']} |")
    lines += ["", "## Orientation and completion among lifted cylinders", "",
              "Exploratory counts for v17b. Sideways and other lifts can differ in many ways, "
              "so changing the orientation alone need not rescue these attempts.",
              "", "| Engine | Width | Sideways at first lift | n | Stable | Native kept |",
              "|---|---|---|---:|---:|---:|"]
    for engine in ("mj", "is"):
        for width in ("46", "54"):
            cells = [r for g, runs in data[engine, "v17b"].items() if g.startswith("cyl"+width) for r in runs]
            for side in (True, False):
                counts = np.zeros(3, dtype=int)
                for r in cells:
                    sel = r["lift"] & (r["side_at_lift"] == side)
                    counts += [sel.sum(), r["stable"][sel].sum(), r["native"][sel].sum()]
                lines.append(f"| {engine} | {width} | {'yes' if side else 'no'} | "
                             f"{counts[0]} | {counts[1]} | {counts[2]} |")
    lines += ["", "## Before contact · v17b on the 46 × 70 mm cylinder", "",
              "Wrist and root positions are logged after each 20 ms step. Observations and previous actions precede it. "
              "Relative wrist subtracts root translation only. Camera gaps require two valid estimates. "
              "Each row uses the first detected contact in either run as a cutoff.",
              "", "| Comparison | Tick or offset | n | Wrist mm | Relative wrist mm | Root mm | Largest encoder gap rad | Previous action gap | Paired camera n | Estimate mm |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    items = {k: v for k, v in divergence["cyl46x70"].items()}
    if check:
        lines += [f"| Startup criterion | {'PASS' if check['passed'] else 'STOP'} | | | | | | | | |"]
        items.update(check["by_run"])
    for name, row in items.items():
        for time, d in row.items():
            if name.startswith("q31") and time.startswith("minus"):
                continue
            vals = ["—" if v is None else str(v) if isinstance(v, int) else f"{v:.4f}" for v in d.values()]
            lines.append(f"| {name} | {time} | " + " | ".join(vals) + " |")
    if check:
        mm = check["first_tick_mm"]
        lines += ["", f"First-tick median over all 128 starts after averaging repeats was {mm['default']:.3f} mm "
                  f"with the default and {mm['encoder']:.3f} mm with encoder initialization. "
                  "The table above excludes cases that already registered contact. "
                  "One-second trials cannot establish a full-task success rate."]
    lines += ["", "## Definitions and limitations", "",
              "After removing MuJoCo auto-reset poses, both engines use the first 599 ticks. "
              "A common lift requires a rise above 30 mm from the first recorded centre and grasp distance under 60 mm. "
              "Entry is within 40 mm horizontally at or after lift. Stable finish additionally requires survival, "
              "withdrawal beyond 80 mm, centre height 10–65 mm above the table and all centres in the last 200 ms "
              "within 5 mm of the endpoint. Without live plate poses this can misclassify rolling and plate motion. "
              "No exact common score can be inferred. First contact uses the original flags in MuJoCo and >1 N in Isaac. "
              "Bootstrap intervals use 20,000 draws over 128 layouts with random seed 31203. "
              "They describe this one set of starts only. V19c has one Isaac repeat. See NOTES.md for interpretation."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--startup", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    plate_xy = check_starts()
    data = {}
    divergence = {}
    records = []
    for pol in ("v17b", "v19c"):
        for geo in GEOMS:
            tag = f"{pol}_{geo}_s1"
            traces = {}
            for eng in ("mj", "is"):
                cell = data.setdefault((eng, pol), {}).setdefault(geo, [])
                for rep in range(1 if (pol, eng) == ("v19c", "is") else 2):
                    trace = read_run(eng, tag, rep)
                    traces[eng, rep] = trace
                    scores = score(trace, eng, plate_xy)
                    cell.append(scores)
                    for i in range(N):
                        records.append(dict(policy=pol, engine=eng, shape=geo, repeat=rep, layout=i,
                                            **{k: v[i].item() for k, v in scores.items()}))
            if pol == "v17b":
                divergence[geo] = {a+b: gaps(traces[a, 0], traces[b, int(a == b)], a, b)
                                   for a, b in (("mj", "mj"), ("is", "is"), ("mj", "is"))}
    assert len(records) == 42*N
    diff = summarize(data)
    check = startup() if args.startup else None
    with (OUT / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (OUT / "summary.json").write_text(json.dumps(
        dict(diameter=diff, pre_contact=divergence, startup=check), indent=2, allow_nan=False) + "\n")
    (OUT / "report.md").write_text(render(data, diff, divergence, check))
    files = sorted(RUN.rglob("*.npz")) + [Path(__file__)]
    if check:
        files += sorted((OUT / "start").glob("*.npz"))
    with (OUT / "inputs.sha256").open("w") as stream:
        for path in files:
            stream.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(Path.cwd()) if path.is_absolute() else path}\n")
    print(f"{len(records)} trials, startup comparison {bool(check)}. Wrote {OUT}/report.md")


if __name__ == "__main__":
    main()
