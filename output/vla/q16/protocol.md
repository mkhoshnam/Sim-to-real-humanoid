### Denver queue for Steps 16–21, launched Dec 14 at 19:16 Berlin

**The user authorized the full simulation sequence, including training.** The status above older VLA entries supersedes their waiting messages. The working reference is v7 with two denoising steps and a raw four-tick prefix. Step 15 got 166/384 under simulated noise. This is a research baseline. No model in this queue has been approved for physical deployment.

**Live record.** On Denver the project is `~/Mohammad/pick_place` and the GR00T workspace is `~/Mohammad/vla`. The queue runs in tmux `pp_vla_q16` from the project directory. Steps run in order. Within each evaluation, GPU 0 and GPU 1 take alternating 64-environment batches. Training uses both together. The first pair took about nine minutes including startup. Budget roughly half a day for the chain. Contention, rendering, conversion and training can change that estimate.

```bash
ssh denver
cd ~/Mohammad/pick_place
R=output/vla/q16
tmux has-session -t pp_vla_q16
tail -25 "$R/queue.log"
ls "$R"/done* "$R"/*.ok 2>/dev/null | tail
nvidia-smi
```

The log is authoritative. BEGIN names a batch and GPU. DONE follows result validation. COMPLETE follows publication. STOP requires inspection. ALL_SIM_STAGES_DONE means the simulation chain ended. A missing tmux session alone says nothing about success. Batch plans are in `jobs16.json`, then `jobs17.json` through `jobs21.json` as stages start, with `jobsrelay.json` for the one-query test. Step 20 uses dataset and training manifests instead. `scripts/vla/q16/stages.py` defines future plans. `choice.json` freezes the carry-forward setting. Neither a negative result nor an inconclusive one cancels the later work.

**Evidence and verification.** Code is isolated under `scripts/vla/q16/`. Each batch has `<tag>.json`, `<tag>.ok`, `isaac_<tag>.log` and, for GR00T, `bridge_<tag>.log`. The .ok file holds the job parameters. The runner checks seed, 64 unique ordered rows, valid layouts, totals, noise and pairing, model and sampler log, query count, delay ticks and preview residual where applicable. Reports recheck episode outcomes and scene identity for paired comparisons. Each completed stage writes a Markdown report, a SHA256 manifest and a `doneN` file. The report replaces only its delimited block below. Concurrent edits detected during publication stop publication and leave the report on disk. Keep the markers intact.

```bash
# From the project on Denver. Replace 16 with a completed stage.
N=16
sha256sum --quiet -c "$R/step$N.sha256"
.venv/bin/python -B scripts/vla/q16/report.py "$N" | diff -u "$R/step$N.md" -
CUDA_VISIBLE_DEVICES="" .venv/bin/python -B scripts/vla/q16/check.py
# For v8 after Step 20
(cd ../vla/runs/v8 && sha256sum --check ../../../pick_place/output/vla/q16/v8.sha256)
```

The first two A batches passed at 19:25 with 31 and 27 kept. Both had zero preview residual. These are partial reference counts only. CPU checks covered generated scenes, colour parsing, the candidate selector, the limiter, prefix sampling and a recount of the first results. See `cpu.log`. The GR00T command parser, v7 processor load, the existing causal-history and prefix tests, and conversion of one prior recording to a temporary episode also passed. Later GPU stages are pending until their own evidence appears.

**Metrics.** Kept means the scripted final placement and withdrawal test passed. Strict is the subset with no other object's final XY displacement over 3 cm. It cannot catch an object that moved and came back. Each failure appears once, in the evaluator's priority order of lost after success, fell before a placement, wrong object first, lifted without placing, reached without lifting, or never reached. Any fall is a separate overlapping safety count. Results show exact two-sided paired binomial tests on discordant episodes. Pair rows and runs sharing a seed can be correlated. Treat secondary contrasts as descriptive. A matched comparison checks object and plate attributes, instruction, target, positions and environment order. A seed does not guarantee bit-identical physics.

**Input contract.** The VLA reads its head RGB history, encoder positions, encoder FK, instruction and optional own cached commands. Commitment is configured before the next delay draw. No future measurements, sampled delay, actor-side simulator masks, object IDs, poses, rewards, success flags or takeover labels enter the VLA. The baseline harness also computes unused expert diagnostics. Their scene labels are disconnected from VLA actions. All new expert-controlled runs in `extra.py` use text-derived colour thresholds or a sensor-only selection, camera RGB-D, encoders, IMU and controller history. The simulator scores outcomes, generates scenes and selects successful recordings offline. The dataset includes no simulator pose or object metadata as policy features. See `docs/DESIGN.md`.

**Additional verification at launch.** `plans_by_choice.json` lists the later batches for every possible Step 16 selection. Training is a single two-GPU stage between collection and confirmation. `launch.sha256` records the queue source, timing distribution, plans and existing evaluation entry points. Run `sha256sum --quiet -c "$R/launch.sha256"` for a drift check. An early preflight in `preflight.log` failed before launching a job because the file was named queue.py, hiding Python's queue module. Renaming it to runner.py fixed that. The live runner started before relay support was added to the validator. Step 18 starts that subpass in a fresh stages.py process which loads the relay-aware version. The original process handles the standard jobs only. A temporary copy of the note passed all six result-marker checks and a simulated tie kept A. A separate CPU test reconstructed all 53 action channels from an existing recording for each commitment length.

#### Step 16 · Command timing and controller preview

36 batches, 384 episodes per condition. v7 two steps, seed 9100–9105, action seed 160000–160005, sensor and RGB noise, eight 25 Hz ticks between observations, frozen prefix only. Timing draws come from `output/vla/step14/d2_timing.json`. This is a batch-one A40 proxy. The controller waits at least the commitment and then starts the new plan at its elapsed index. A cold start waits stationary. All settings keep both arm and hand rate limits.

| Setting | Committed ticks | Prefix supplied |
|---|---:|---|
| A | 4 | Raw plan, current baseline |
| D | 5 | Preview of rate-limited targets |
| B | 5 | Raw plan |
| C | 4 | Preview of rate-limited targets |
| E | 6 | Raw plan |
| F | 6 | Preview of rate-limited targets |

`commit.py` previews two 50 Hz updates per tick from the last issued command. It samples the first half-step to match recording. `bridge.py` reconstructs the wrist FK and action channels from these commands for limited runs. After issue, `scene.py` checks all 16 commanded channels against the preview with a tolerance of 1e-5 rad. This verifies commands before actuator lag, not physical joint tracking. A preview is also checked in raw runs. A request overrun means the robot had to use more of the old plan than the model was given.

D vs A is the main test. B and C separate the timing and preview changes. E and F test the longer wait. For carry-forward require positive net wins, exact p ≤ .05 for D or ≤ .01 for another candidate, at least as many strict successes and no more falls than A. Choose the most net wins among eligible settings, breaking ties by descending letter. Otherwise keep A. This is a development selection with several comparisons. Step 21 repeats a selected change on unused scenes.

<!-- Q16_RESULTS_16 -->

Pending. See queue.log for current batches.

<!-- END_Q16_RESULTS_16 -->

#### Step 17 · Noise and checkpoint controls

12 batches. Replay 9000–9005 and action seeds 150000–150005 with two denoising steps, four raw ticks and the Step 15 timing draws. Compare clean v7 against the six saved noisy v7d2 batches. Then compare a new noisy v5 two-step run against that same noisy v7 reference. Verify identical layouts and delay sequences. This measures the combined effect of sensor and image corruption under this setup. It also checks whether v5 benefits from the faster sampler. The model contrast still includes differences in the clean-timestep handling and training history. Do not infer the effect of one training change.

<!-- Q16_RESULTS_17 -->

Pending.

<!-- END_Q16_RESULTS_17 -->

#### Step 18 · Language, position and a fast controller

24 batches including the relay. Two clean seeds 9200–9201 per setting give 64 paired scenes. Each pair has identical layouts and starting poses. Candidates are inside the trained workspace. Object pairs have two same-shaped blocks of different colours. Shape pairs have a block and cylinder of the same colour. Plate pairs have one object and two equal-size plates. Target side is randomized. Each family has a second pass with exchanged candidate positions and a same-instruction control. The same row receives the same action seed across passes. Within a pair the two rows draw their own action noise. The repeat control measures that variation. Both-in-pair success requires both final placements. The choice proxy is correct first lift for both object instructions or ever placing on each requested plate for a plate pair. An unsuccessful reach need not imply misunderstanding.

`challenges.py` supplies the three generators. On object and plate pairs, a rule baseline parses the two named colours, thresholds camera pixels and uses v17b at 50 Hz. On object pairs a separate relay requests one initial v7 plan while stationary. It projects the predicted wrist poses to the grasp point and selects the nearest visible RGB-D colour centroid along the first 30 predicted ticks, excluding the named plate hue. It abstains on an empty candidate set. v17b then moves using that hue and the named plate colour. The report measures this selector separately from task success. This is a constrained hue-based interface, with no shape disambiguation, no replanning by GR00T and no claim about open-vocabulary grounding. It can fail if the plan is inaccurate or a colour is missed. These clean tests cannot establish robustness to real lighting.

<!-- Q16_RESULTS_18 -->

Pending.

<!-- END_Q16_RESULTS_18 -->

#### Step 19 · Thin-cylinder coverage and recovery data

26 batches. Seeds 9400–9409, 640 attempts per teacher setting, force a target of radius 22 mm and height 80 mm while retaining other objects. Both teachers use the same frozen v17b weights. The second subtracts 8 mm from a valid camera-estimated object height to test a lower pinch. This is a fixed offset for the whole setting. No simulator shape or dimension is sent to the controller. Compare kept, strict and falls. Keep successful demonstrations, preferring the unmodified controller when both succeed on a scene. This is targeted collection, with success-selection bias still present.

Recovery uses 384 noisy scenes, seeds 9500–9505. The selected v7 controller drives until a sampled 0.30–2.00 s takeover rounded down to the recording grid. The expert tracks the scene throughout. Its hand command is rate-limited from the actually issued command at takeover. The recorder saves 25 Hz encoder and issued target pairs, the learner's corrupted camera stream and up to 20 context frames before takeover. Reject already successful takeovers and clips with fewer than 40 expert frames. Keep up to two seconds past first success. The post-takeover VLA output is ignored. The normal preview check is omitted for these mixed-control trials. Thin expert clips use the rendered high-resolution RGB for recording and the expert's own noisy perception for control.

Raw clips go under `../vla/raw/q16/<tag>/`. Each has MP4, NPZ and JSON. Check `first_frame + loss_start == round(25 * dagger_switch_s)` for recovery. No samples begin in learner-controlled context. This is the second DAgger-style round, with early correction and successful recoveries only.

<!-- Q16_RESULTS_19 -->

Pending.

<!-- END_Q16_RESULTS_19 -->

#### Step 20 · Train a separate v8 on both A40s

`dataset.py` creates `../vla/datasets/g1_pickplace_v8`. Existing v5 parquet and video files are hardlinked and treated as immutable. Never edit a linked file in place. Metadata, new parquet and statistics belong to v8. The base has 4,709 episodes. New successful videos are linked from the raw clips. Validate duration, frame dimensions, arrays, command layout, sequence alignment and valid start counts. Original sampling weights stay unchanged. Target 8% thin and 8% recovery starts by expected weight, capped at four times the native window count for each family. Record actual expected shares in `dataset.json`. A zero weight excludes every start before takeover. Both new families must be nonempty.

`train.sh` uses GR00T's environment after explicitly setting the device list. The flat checkpoint view in `output/vla/q16/v7_base` links to v7 weights, config and its nested processor JSONs for training. No v7 files are rewritten. `train_entry.py` changes the prefix sampler in the two training processes only. The mix is 25% empty, 50% the selected length, 25% uniform over four to six. Supervise the unfrozen suffix, learn from issued commands and retain the corrected history lookup. This is a combined training experiment. A benefit cannot be attributed separately to sampling, additional steps or demos.

3,000 updates from v7, both A40s, global batch 32, LR 1e-5, seed 8 for data, vision tuning enabled, previous colour jitter. No intermediate model exports. Inspect `stats.log`, `train.log`, `gr00t.patch`, `trained.json` and `v8.sha256`. The new export is `../vla/runs/v8`. Existing exports or an incomplete dataset block overwrites. Disk allocation is checked before recording and again before training. No promise of completion if another job consumes shared quota.

<!-- Q16_RESULTS_20 -->

Pending.

<!-- END_Q16_RESULTS_20 -->

#### Step 21 · Held-out confirmation and hardware readiness

32 batches plus six if Step 16 changed the baseline. Compare v7 and v8 with the same selected controller, two denoising steps and matched noise on 9300–9305. If the selected controller differs from A, repeat raw A with v7 for an independent matched comparison. Primary v8 criterion is more kept placements than selected v7, exact paired p ≤ .05, strict count no lower and falls no higher. Additional checks use four new thin seeds 9600–9603 and clean language pairs on 9700–9701. These are secondary checks. Keep v7 available even if v8 passes. No automatic promotion or robot deployment.

<!-- Q16_RESULTS_21 -->

Pending.

<!-- END_Q16_RESULTS_21 -->

**Hardware remains pending.** There is no identified deployment computer or connected D435 available to this queue. Never substitute Denver timing for a G1 measurement. First collect a no-motion trace on the intended computer under normal load with command transport disabled. Use `scripts/real/record_d435.py` for camera timestamps and the stationary, moving-object, waist-motion and occlusion recordings. Confirm that clocks are aligned. Include preprocessing and the queue in a batch-one dry run. The camera logger alone does not produce this end-to-end trace. Supply warm requests in `output/vla/q16/hardware.csv` with header `capture,arrival,request,reply,would_send`, seconds on one host clock, at least 100 rows. `timing.py` is read-only. Step 21 also reads the trace if available. Inspect median, p95, p99 and inference overruns for each commitment. A would-send timestamp excludes transport and motor delay. Re-run matched simulation with deployment measurements before interpreting transfer. Before any powered rehearsal verify the runtime monitor, limits, stop path and self-collision coverage with the operator. Physical trials require a separate supervised session. This queue contains no hardware motion code.

**Disk and recovery.** Denver's available quota was initially under 1.3 GB. The complete superseded v6 run was copied to the workstation at `/home/mohammad/pick_place_archive/2026-12-14/v6`, checked against `v6.sha256` twice, and both Denver shards were checked again before removing those two files only. `../vla/runs/v6/ARCHIVED.txt` points to the archive. A temporary allocation of 7.65 GB succeeded after cleanup. Keep v4, v5, v7, v17b, all frozen models and previous results. To restore v6 when space permits, run `cd ~/pick_place_archive/2026-12-14 && sha256sum -c v6.sha256` on the workstation, copy the two verified model shards back into Denver's `~/Mohammad/vla/runs/v6/` and verify their hashes there before use.

To pause before the next batch or stage, create `output/vla/q16/PAUSE`. Active batches and training can finish. Inspect partial results before resuming. Preserve them outside the active tag if a rerun is necessary. A completed .ok job is revalidated within an unfinished stage. Completed stages are skipped. Do not start a second copy or overwrite a partial training directory. When the queue is stopped and the issue has been resolved, remove only the PAUSE marker if present and run from the project on Denver.

```bash
tmux new-session -d -s pp_vla_q16 '.venv/bin/python -Bu scripts/vla/q16/runner.py >>output/vla/q16/queue.log 2>&1'
```

