# Handoff: G1 + Dex3 pick-and-place (read this first on a new machine)

Written Dec 18, 2026, before access to the original workstation ended. This file explains what the project is, the
rules it follows, where it stands, how to set it up again and what is not in the repository. The detailed history,
every experiment protocol, every result and every review is in **[NOTES.md](NOTES.md)**. The input contract of the
policy is in **[docs/DESIGN.md](docs/DESIGN.md)**.

## 1. The project in one paragraph

A Unitree G1 humanoid with a Dex3 right hand stands at a table, hears an instruction ("put the red cylinder on the blue
plate"), finds the object and plate with its head D435 camera, picks the object up and places it on the plate. An RL
motor expert (PPO, trained in MuJoCo / mjlab) does the manipulation; a learned shape selector picks the target from the
instruction; rule-based decision layers decide when to look again (turn the waist for a second view) and when the task
is done (hold still). Everything is evaluated zero-shot in a second simulator, Isaac Lab (PhysX + RTX rendering). The
work is simulation-only for now; the real robot is not connected.

## 2. Rules that apply to every change (from the user)

1. **No simulator information in the actor or in any runtime decision. "Anything means anything."** Allowed inputs:
   head RGB-D through the real perception code (`src/g1pp/perception.py`, colour thresholds, no simulator masks),
   joint encoders, IMU, forward kinematics with fixed calibration, the instruction, the robot's own previous commands and
   robot-side timestamps. Simulator state is allowed only for scene generation, rewards, the critic, scoring and offline
   diagnosis. Update the table in `docs/DESIGN.md` whenever an actor or controller input changes.
2. **Frozen results are never modified:** v12, v13, `v13_init`, v11b, v15 `model_4799` (+ `v15_bodysafe/export`,
   `output/dev/safety/safety_cfg_v15.json`), v17b `model_5400` (SHA-256 `737718909fc3d37d…`) and
   `output/deploy/v17b5400/`, the GRU runs, `v17_real/model_5000.pt`. New work starts from copies. Shared code gets
   opt-in flags only; the default path must reproduce the frozen results.
3. **Experiments:** each one addresses a measured failure, a transfer risk or a decision-relevant uncertainty. Metric,
   baseline, expected effect and stopping rule are written into NOTES.md *before* running. Advance to the next step only
   on a realistic improvement; otherwise stop, document, and write messages for the user and the reviewer.
4. Keep NOTES.md current after each meaningful step; delete runs and files that are no longer useful. Videos of good
   policies and milestones go in `output/video/`.
5. For now, do not propose real-robot or real-camera tests (the robot is not connected); focus on simulation.

The same rules, as written for Claude Code, are in `CLAUDE.md` and `docs/claude_memory/` (see section 8).

## 3. Where it stands (Dec 18, 2026)

**Reference system:** expert v17b `model_5400` (`output/deploy/v17b5400/`) + learned shape selector
(`output/vla/q22/shape.pt`) + look-again controller `--look look --timing q28 --clear raise --rule abs` + task-done hold
`--done_hold`.

| Step | Result | NOTES anchor |
|---|---|---|
| 27 / 28A2 | Looking again when the first view has no defensible target: both instructions kept +18.9 pp over always-act (replicated on fresh seeds). `abs` confidence rule adopted. | `#step27`, `#step28a2-results` |
| 30 Phase 3 | V19c (topple penalty, 35% cylinders, 800 more PPO updates) passed the MuJoCo shape screen | `#step30-p3-results` |
| 30 Phase 4 | V19c does **not** transfer to Isaac (both kept +0.4 pp); rejected, v17b stays | `#step30-p4-results` |
| 31A | Late falls after placement are a commanded backward lean; continued PPO drifts this posture. A robot-side task-done hold (`scripts/vla/q24/done_trigger.py`) cut late falls 10 → 1 for v17b; adopted | `#step31a`, `#step31a-results` |
| 31A2 | The hold passes all four stresses (camera latency/drop, light, arm stiffness, occlusion); late falls to 0 | `#step31a2-results` |

**Open items, in the order the reviewer recommended (see `#step31a2-review` and the end of NOTES.md):**
1. Step 31B: matched MuJoCo vs Isaac study of tall-cylinder grasping (46 × 70 mm cylinder kept in only about 37% of
   requests; the biggest single failure group). Separate height, diameter, approach, contact physics and closure timing.
2. An offline feasibility study of predicting grasp failure early from robot-side signals, with a pre-set criterion (at
   least 31 recoverable pairs of 1,024 for a 3 pp gain) before any training.
3. Wrong-object holds (about 1–2% of hold firings) trace back to target selection and tracking, not the hold.
4. Research framing: the user's view (Dec 18) is that the work so far is mainly engineering and lacks a novel idea.
   Candidate questions drawn from our findings: failure-mode substitution across physics engines, drift of
   reward-unconstrained behaviour during fine-tuning, and a learned act / look / stop decision driven by value of
   information. A literature check comes before any new experiment.

## 4. Repository map

| Path | Content |
|---|---|
| `NOTES.md` | The lab notebook: plan, status line at the top, every run, protocol, result and review (≈ 570 KB). |
| `docs/DESIGN.md` | Actor and controller input contract (what each input is and where it comes from). |
| `docs/CANDIDATES.md` | Frozen policies, history and how to reproduce them. |
| `docs/claude_memory/` | The Claude Code memory files of this project (user rules and preferences). |
| `src/g1pp/` | Robot model, perception (shared with the real robot), IMU estimator, safety monitor, runtime, mjlab task (`tasks/pick_place/`: env config, rewards incl. the V19 topple terms, terminations, observations). |
| `scripts/train.sh`, `scripts/eval.py`, `scripts/export_policy.py` | Training, MuJoCo evaluation, ONNX + deploy-spec export. |
| `scripts/dev/` | MuJoCo diagnostics (`check_v17.py`, `check_pusher.py`, `post_place_mj.py`, …). |
| `scripts/isaac/` | Isaac Lab runner (`run.sh`), robot conversion, kinematics and property checks. |
| `scripts/vla/q24/` | **The current Isaac benchmark:** `scene_look.py` (scene, perception, expert, look controller, hold, stress flags), controllers (`look_q28.py`, `done_trigger.py`), run queues (`run_q30i.sh`, `run_q31a.sh`, `run_q31a2.sh`), analyses (`analyze_q30i.py`, `analyze_q31a.py`, `analyze_q31a2.py`), diagnostics (`fall_diag_q31a.py`, `rest_trigger_q31a.py`, `grasp_diag_q30b.py`), tests (`test_look_q28.py`, `test_done_trigger.py`, …). |
| `scripts/vla/q22/`, `q16/` | Learned shape selector and the instruction challenges. |
| `scripts/vla/` (top level) | VLA dataset builder, GR00T bridge server, VLA evaluation scenes and reports. |
| `vla_external/` | Small files from `~/Mohammad/vla` (GR00T scripts, logs, our GR00T patch); see its README for the large parts. |
| `assets/g1_dex3/`, `assets/g1_dex3_usd/` | Built MJCF (MuJoCo) and converted USD (Isaac) of the G1 + Dex3. |
| `logs/rsl_rl/g1_pick_place/` | Every kept training run with its checkpoints, `params/` (env and agent YAML) and TensorBoard events. |
| `logs/console/` | Training console logs. |
| `output/deploy/` | `v17b5400/` (reference expert: ONNX, deploy spec, safety config, checksums) and `v19c6199/` (rejected candidate, kept as a record). |
| `output/vla/q*/` | Results of every Isaac experiment: per-run JSON, `provenance.json` (hashes), `queue.log`, `report.md`. |
| `output/dev/` | MuJoCo screens (`v19/`, `v19cd/` reports), the 31A MuJoCo probe (`q31a/`), safety calibration. |
| `output/video/` | Milestone videos (MuJoCo and Isaac). |
| `tests/` | Unit tests (camera timing, safety, real-robot script formats). |

## 5. Setting up on a new machine

The original machine was `denver` (2× NVIDIA A40, shared; Python 3.12; `uv`). Paths in scripts assume the project at
`~/Mohammad/pick_place` and Isaac Lab at `~/Mohammad/isaaclab_ws/env_isaaclab`; adjust `scripts/isaac/run.sh` if yours
differ.

**MuJoCo / training side (mjlab 1.6.0, MuJoCo Warp):**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh          # if uv is missing
cd pick_place
uv sync                                                  # creates .venv from pyproject.toml + uv.lock
uv run python -B scripts/vla/q24/test_done_trigger.py    # quick check that the package imports
# headless rendering for videos: g1pp.video.use_cpu_gl() (Mesa EGL); EGLError tracebacks at exit are harmless
```
Needs an NVIDIA GPU with CUDA for MuJoCo Warp. `third_party/mujoco_menagerie` is only needed to rebuild the MJCF
(see `third_party/README.md`).

**Isaac side (evaluation):** Isaac Lab 2.3.2 on Isaac Sim 5.1 in its own environment (pip install per the Isaac Lab
docs). Nothing of ours is installed into it: `scripts/isaac/run.sh` activates it and puts `src/` on `PYTHONPATH`.
RTX rendering is not bit-repeatable, which is why every Isaac comparison uses 3 repeats and a layout bootstrap.

## 6. Reproducing the key results

```bash
# MuJoCo screens of an expert (v17 world, level 4; pusher levels 4 and 0)
uv run python -B scripts/dev/check_v17.py --run logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real \
  --checkpoint model_5400.pt --level 4 --num_envs 128 --seed 1 --out /tmp/v17_s1.json
uv run python -B scripts/dev/check_pusher.py --run logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real \
  --checkpoint model_5400.pt --level 0 --num_envs 128 --seed 1 --out /tmp/l0_s1.json

# One Isaac benchmark run of the reference system (64 environments, one seed)
CUDA_VISIBLE_DEVICES=0 scripts/isaac/run.sh scripts/vla/q24/scene_look.py --export output/deploy/v17b5400 \
  --num_envs 64 --seed 11200 --hand_rate_limit --noise --pair --challenge shape --matched_size --size_rng \
  --selection learned --layout edge --timing q28 --cand_meta --look look --clear raise --rule abs --done_hold \
  --name demo/ref_11200
# -> output/vla/demo/ref_11200.json  (add --trace --diag_quat --diag_bodies for per-step traces)

# Full experiment queues (each writes provenance, runs, and the report at the end; about 4-5 h on 2 A40s)
bash scripts/vla/q24/run_q31a2.sh        # robustness of the hold
# Analyses can be rerun from the saved JSONs at any time:
uv run python -B scripts/vla/q24/analyze_q31a2.py   # -> output/vla/q31a2/report.md

# Training a continuation (example: the V19c recipe; resumes from the frozen v17b checkpoint read-only)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B -u scripts/vla/q24/train_v19cd.py v19c
```
The per-run JSONs, reports and provenance of every experiment are in `output/vla/q*/`, so all reported numbers can be
re-derived without rerunning simulation. Analyses that read per-step traces (`*_trace.npz`) need the traces (section 7).

## 7. What is NOT in the repository

| Item | Size | Where it was | Notes |
|---|---|---|---|
| Per-step Isaac traces and dumps `output/vla/**/*.npz` | 11.7 GB | denver `~/Mohammad/pick_place/output/vla/` | Needed only for trace-level diagnostics (fall, tipping, trigger replay). Regenerate with the run queues (`--trace` is on repeat 0). |
| Isaac console logs `output/vla/**/isaac_*.log` | 72 MB | same | Start-up output; results are in the JSONs. |
| `.venv/` | 6.3 GB | project | `uv sync` rebuilds it. |
| `output/inspect/gauge_net/data_*.npz` | 1.6 GB | denver, project | Training pictures of the gauge network; rebuild with `scripts/inspect/gauge_data.py`. |
| `output/inspect/knob/{traj,tmp}/`, `*.mjb` | 3.2 GB | denver, project | Compiled models and motion traces of the switch tests (Steps 47-48). |
| `logs/rsl_rl/g1_{walk,approach*,button*,switch*}/*/model_*.pt` | about 0.5 GB | denver, project | In-between checkpoints; the ones results depend on are in git (see `.gitignore`). |
| `third_party/mujoco_menagerie/` | 56 MB | project | Re-clone, see `third_party/README.md`. |
| VLA models, datasets and runs | about 58 GB | denver `~/Mohammad/vla/` | See `vla_external/README.md`. |
| `~/Mohammad/pick_place_backups/2026-12-12_candidates` | 138 MB | denver | Copies of the frozen candidates; the originals are in `logs/rsl_rl/`. |

To keep the traces of the latest experiments (needed for Step 31 diagnostics), copy them off denver while access lasts,
for example:
```bash
ssh denver 'cd ~/Mohammad/pick_place && tar cf - output/vla/q30i/*_trace.npz output/vla/q31a/*_trace.npz \
  output/vla/q31a2/*_trace.npz | gzip -1' > q30i_q31a_q31a2_traces.tar.gz     # roughly 4-5 GB
```
Store the archive on a drive or cloud storage of your choice (GitHub release assets are limited to 2 GB per file).

## 8. Continuing with Claude Code on another machine

- `CLAUDE.md` (project instructions) is in the repository root and is read automatically.
- The memory files in `docs/claude_memory/` were the per-user memory of this project. To restore them, copy them to
  `~/.claude/projects/<project path with every "/" replaced by "-">/memory/` on the new machine, for example
  `~/.claude/projects/-home-you-pick_place/memory/`. `MEMORY.md` is the index.
- Some instructions are specific to denver (ssh, tmux session names `pp_*`, the shared GPUs, the read-only Isaac Lab
  install, the disk quota). Update `CLAUDE.md` and the memory files if the new machine differs.
- Start a new session with: "Read HANDOFF.md and the status line at the top of NOTES.md, then continue."

## 9. Committing this repository to GitHub

Do this on denver (the files live there, git 2.34 is installed and github.com is reachable), or on any machine that has
the folder. Create an **empty private** repository on github.com first (no README, no .gitignore).

```bash
ssh denver
cd ~/Mohammad/pick_place
git init -b main
git config user.name  "Your Name"
git config user.email "you@example.com"
git add -A
git status --short | wc -l            # about 3,200 files
git ls-files -z | xargs -0 du -b | sort -n | tail -3   # largest file about 40 MB (GitHub limit 100 MB)
git commit -m "G1 + Dex3 pick-and-place: code, notes, models and results (handoff Dec 18, 2026)"
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main               # user name + a personal access token (classic, "repo" scope) as the password
```
The push uploads about 0.6 GB once. Afterwards, on the new machine: `git clone https://github.com/<your-user>/<your-repo>.git`,
then follow section 5.
