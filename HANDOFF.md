# Handoff: G1 + Dex3, learned manipulation and inspection (read this first)

Written 25 Dec 2026, before access to the original machines ends (early January 2027). It says what the project is, what
works, how to run it, where everything is and what is not in git.

**Read in this order**
1. This file.
2. The status line at the top of [NOTES.md](NOTES.md), then its step index. NOTES is the lab notebook: every plan, run,
   result, mistake and review.
3. [docs/SCRIPTS.md](docs/SCRIPTS.md): what every script and module does.
4. [docs/DESIGN.md](docs/DESIGN.md): every input the robot's policies use and where it comes from.
5. [output/video/README.md](output/video/README.md): the videos.

## 1. The project

A Unitree G1 humanoid with a Dex3 right hand, **in simulation only** (MuJoCo through mjlab, checks in Isaac Lab). The
real robot was never connected. Two parts:

| Part | Dates (2026) | Question |
|---|---|---|
| A. Pick and place | 4 - 23 Dec | Put the named object on the named plate, camera only. RL expert, then a VLA (GR00T), then studies of why two simulators disagree. |
| B. Inspection of energy equipment | 23 - 25 Dec | Walk to a panel, read a pressure gauge, turn a selector switch or press a button. Everything learned. |

The longer aim: a main-conference (CoRL) paper, work relevant to inspecting energy assets (Kiefer), and later a real G1.

## 2. Rules (from the user; they apply to every change)

1. **The robot uses only what the real robot has**: camera colour and depth, joint encoders, IMU, its own earlier
   commands, clocks, the operator's words. "Anything means anything": nothing from the simulator in a policy or in a
   run-time decision, not even with noise added. Simulator values are allowed for building the world, rewards, the
   critic, scoring, and (approved 24-25 Dec) as **training answers for the perception networks**.
2. Frozen results are never modified (list in NOTES.md section 2h, and `output/inspect/**/frozen*.sha256`,
   `output/finder/needle/frozen.sha256`). New work starts from copies; shared code gets opt-in flags only.
3. Write the plan and the pass mark in NOTES.md before an experiment. Move on only after a real improvement.
4. Keep NOTES.md current, delete what is useless, put videos in `output/video/`.

## 3. Where it stands (25 Dec 2026)

### Inspection (part B), all learned skills

| Skill | Learned by | Weights | Result in simulation |
|---|---|---|---|
| Walking, standing (legs) | RL | `logs/rsl_rl/g1_walk/*walk_a5/model_6098.pt`, `*stand_a1/model_7597.pt` | used by all below |
| Walk to the panel, look for it first | RL | `logs/rsl_rl/g1_approach_search/*/model_4799.pt` | 95.5% get there (512 starts) |
| Turn the selector switch | RL | `logs/rsl_rl/g1_switch_legs/*/model_500.pt` | 98.8% (512), no falls |
| Press the button | RL | `logs/rsl_rl/g1_button_legs/*/model_600.pt` | 100% (512), no falls |
| Find switch plate and dial | network | `output/finder/finder.pt` | plate found 88.6% (colour rule 27.7%) |
| Find button and lamp | network | `output/button/button.pt` | button found 91% (colour rules 59%) |
| Read the switch lever | network | `output/lever/lever.pt` | answers 95%, 94% within 8 deg |
| Read the gauge | two networks | `output/inspect/gauge_net/net.pt`, `output/finder/needle.pt` | see the round |
| Which reading to report | network | `output/gauge_trust/net.pt` | |
| When to stop walking | trial and error | `output/when_to_work/net.pt` | same success, 3 s less walking |
| Sentence to task list | ready language model (Qwen3-VL-2B), not trained | none | 35 of 40 sentences; **not connected to the round** |

**Full round** (walk, read the gauge, turn the switch; 256 rounds, seed 777, random gauge place): switch turned 93.4%,
gauge read correctly 88.7% with **0 wrong readings**, both 83.6%, 0 falls. NOTES steps 62 and 63.

**Not learned:** distance and facing (computed from depth), low-level motor control and the IMU filter, the order of
tasks in the round (fixed in code). The button is not part of the full round.

### Pick and place (part A)

- **Reference system:** RL expert v17b `model_5400` (`output/deploy/v17b5400/`) + learned shape selector
  (`output/vla/q22/shape.pt`) + look-again controller (`--look look --timing q28 --clear raise --rule abs`) + hold when
  done (`--done_hold`). NOTES steps 27-31.
- **VLA:** GR00T N1.7 fine-tuned on demonstrations from the RL expert; "VLA v7" is the reference. On the same
  scenes it reached 63-71% where the RL expert with a colour rule reached 91-97%; with camera noise and delay about 44%.
  It did not learn shape words. NOTES section 2i.
- **What the studies found** (NOTES steps 33-42): MuJoCo and Isaac give opposite verdicts about faster finger closing
  (seen in four policies); "both simulators must agree" was inconclusive as a method; matching the motor model gave a
  small repeatable gain with an established technique. **No new method came out, and the research question for the paper
  is still open.**

## 4. Run the current results

All from the project folder, on a machine with an NVIDIA GPU (`export PATH=$HOME/.local/bin:$PATH` if `uv` is not found).

```bash
# the full inspection round with everything learned (result json + video)
uv run python scripts/eval_round.py \
  --steer logs/rsl_rl/g1_approach_search/2026-12-25_10-21-31_approach_search_v1/model_4799.pt \
  --switch logs/rsl_rl/g1_switch_legs/2026-12-25_00-30-48_switch_legs_v1/model_500.pt \
  --finder --lever --gauge --when output/when_to_work/net.pt --chance 0.98 --hold 0.6 \
  --num_envs 256 --seed 777 --name my_round
#   -> output/inspect/round_learned/my_round.json, output/video/learned_round/my_round.mp4   (--video 0: no video)

# turn the switch
uv run python scripts/eval_skill.py --task switch --legs learned --finder --lever \
  --run logs/rsl_rl/g1_switch_legs/2026-12-25_00-30-48_switch_legs_v1 --checkpoint model_500.pt
# press the button
uv run python scripts/eval_skill.py --task button --legs learned --finder \
  --run logs/rsl_rl/g1_button_legs/2026-12-25_00-45-29_button_legs_v1 --checkpoint model_600.pt
# walk to the panel
uv run python scripts/dev/walk_lost.py \
  logs/rsl_rl/g1_approach_search/2026-12-25_10-21-31_approach_search_v1/model_4799.pt --finder

# unit tests
for t in tests/test_*.py; do uv run python -B $t; done
```

On 25 Dec the round, the three skill tests and the unit tests were run from a copy holding only the files in git, and
all ran.

The sentence planner needs a second environment with `transformers` and the model `Qwen/Qwen3-VL-2B-Instruct` (on denver:
the GR00T environment): see the top of [plan.py](scripts/instruct/plan.py). Pick-and-place commands: section 8 below.

## 5. Train again

**Policies (PPO).** `TASK=<task> scripts/train.sh <run name> <gpus>`; settings of each finished run are in its `params/`
folder. To continue from a checkpoint add
`--agent.resume True --agent.load-run <run folder> --agent.load-checkpoint model_N.pt`.

| Policy | Task | Started from |
|---|---|---|
| walk_a5, stand_a1 | `G1-Dex3-Walk`, `G1-Dex3-Stand` | a chain of walk runs; stand from walk_a5 |
| switch_v1 | `G1-Dex3-Switch-Cam` | new (stopped at 200) |
| switch_legs_v1 | `G1-Dex3-Switch-Legs-Cam` | switch_v1 `model_200`, copied to `logs/rsl_rl/g1_switch_legs/init_switch_v1/` |
| button_v1, button_legs_v1 | `G1-Dex3-Button-Cam`, `G1-Dex3-Button-Legs-Cam` | the same pattern (`init_button_v1`) |
| approach_v1, v2 | `G1-Dex3-WalkToSwitch-Cam` (2048 envs) | new, then v1 `model_200` |
| approach_search_v1 | `G1-Dex3-WalkToSwitch-Search-Cam` (2048 envs) | approach_v2 it. 2800 through `scripts/dev/approach_search_init.py` |

**Perception networks** (training pictures are not in git; make them first). The commands below write **new** weight
files, so the kept ones are not overwritten.

```bash
# finder for switch plate and dial (use different --first for train / val / test)
uv run python scripts/finder/data.py --first 0      --scenes 14000 --out output/finder/data/train
uv run python scripts/finder/data.py --first 100000 --scenes 500   --out output/finder/data/val
uv run python scripts/finder/data.py --first 200000 --scenes 2000  --out output/finder/data/test
uv run python scripts/finder/train.py --out output/finder_new
# button and lamp
uv run python scripts/finder/data.py --buttons --first 300000 --scenes 9000 --out output/button/data/train
uv run python scripts/finder/data.py --buttons --first 310000 --scenes 500  --out output/button/data/val
uv run python scripts/finder/data.py --buttons --first 320000 --scenes 1500 --out output/button/data/test
uv run python scripts/finder/train.py --data output/button/data --out output/button_new --name button.pt
uv run python scripts/finder/eval_button.py --weights output/button_new/button.pt --out output/button_new/test.json
# lever
uv run python scripts/finder/data.py --first 200000 --scenes 9000 --out output/lever/data/train
uv run python scripts/finder/data.py --first 210000 --scenes 500  --out output/lever/data/val
uv run python scripts/finder/data.py --first 220000 --scenes 1500 --out output/lever/data/test
uv run python scripts/lever/train.py --out output/lever_new/lever.pt
# gauge needle
uv run python scripts/inspect/gauge_data.py
uv run python scripts/inspect/gauge_train.py --weights output/gauge_new/net.pt
# when to stop walking (trial and error)
uv run python scripts/stop/data.py --steer <walk model> --switch <switch model> --finder
uv run python scripts/stop/train.py --weights output/when_to_work_new/net.pt
# which gauge reading to trust (uses the picture logs of earlier rounds, in git)
uv run python scripts/gauge_trust_train.py --train dev_gauge_s6 dev_gauge_s7 --choose dev_gauge_s5 \
  --weights output/gauge_trust_new/net.pt
```

`scripts/inspect/gauge_threshold.py` writes the "not sure" line into the kept gauge weights: run it only on a copy of
the project.

## 6. Where things are

| Path | Content |
|---|---|
| `src/g1pp/` | Robot model, camera code (the same for robot and simulator), learned networks, tasks (`tasks/pick_place`, `walk`, `switch`, `button`, `approach`) |
| `scripts/` | Training, testing, data making: see [docs/SCRIPTS.md](docs/SCRIPTS.md) |
| `assets/` | The built G1 + Dex3 models (MuJoCo MJCF, Isaac USD) |
| `logs/rsl_rl/` | Kept checkpoints with their settings, TensorBoard files, test numbers |
| `logs/console/` | Training and test printouts |
| `output/` | Network weights, test results (json), deploy exports, videos |
| `docs/` | Design, script list, candidates, memory files for Claude Code, the Kiefer presentation |
| `vla_external/` | Scripts and changes from the VLA folder that lived outside the project |
| `tests/` | Unit tests |

## 7. Set up on a new computer

```bash
git clone git@github.com:mkhoshnam/Sim-to-real-humanoid.git pick_place
cd pick_place
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is missing
uv sync                                              # Python 3.12, mjlab 1.6.0, MuJoCo Warp; from uv.lock
```

- Needs an NVIDIA GPU with CUDA. Training used one or two A40 cards (46 GB); testing needs much less.
- Keep the folder at `~/pick_place` or anywhere: the inspection code uses relative paths. Some older shell scripts
  (`scripts/isaac/run.sh`, `scripts/inspect/final_eval.sh`, `scripts/vla/`) expect `~/Mohammad/...`; edit those paths.
- Videos are rendered on the CPU through Mesa EGL (`g1pp.video.use_cpu_gl()`); EGL error messages at exit are harmless.
- Isaac (part A tests only): Isaac Lab 2.3.2 on Isaac Sim 5.1 in its own environment; `scripts/isaac/run.sh` puts
  `src/` on `PYTHONPATH`.
- `third_party/mujoco_menagerie` is only needed to rebuild the robot model (see `third_party/README.md`).

## 8. Pick and place: main commands

```bash
# MuJoCo test of the expert
uv run python -B scripts/dev/check_v17.py --run logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real \
  --checkpoint model_5400.pt --level 4 --num_envs 128 --seed 1 --out /tmp/v17_s1.json
# one Isaac run of the reference system -> output/vla/demo/ref_11200.json
CUDA_VISIBLE_DEVICES=0 scripts/isaac/run.sh scripts/vla/q24/scene_look.py --export output/deploy/v17b5400 \
  --num_envs 64 --seed 11200 --hand_rate_limit --noise --pair --challenge shape --matched_size --size_rng \
  --selection learned --layout edge --timing q28 --cand_meta --look look --clear raise --rule abs --done_hold \
  --name demo/ref_11200
```
Every Isaac experiment keeps per-run JSON, hashes and a report in `output/vla/q*/`, so reported numbers can be checked
without running the simulator again.

## 9. What is not in git, and what to copy before access ends

Git holds the code, notes, kept models, results and videos. It does **not** hold:

| Item (on denver) | Size | Needed? |
|---|---|---|
| `~/Mohammad/vla/runs/v7` | 6.5 GB | **Copy if you want the fine-tuned VLA.** Retraining needs the data below. |
| `~/Mohammad/vla/datasets/` | 8.7 GB | Copy if you want to retrain the VLA without making the demonstrations again. |
| rest of `~/Mohammad/vla/` | about 43 GB | No: base model and GR00T code are downloadable, other runs were not adopted. |
| `output/vla/**/*.npz` | about 108 GB | No, unless you want per-step analysis of the simulator studies (some can be remade by the run queues). |
| training pictures (`output/*/data/`, `*.npz`) | some GB | No: the scripts make them again. |
| in-between checkpoints of walk / switch / button / approach | under 1 GB | No: the ones the results use are in git. |

To copy the VLA to an external drive (run on your own computer while you still reach denver):
```bash
rsync -a --info=progress2 denver:Mohammad/vla/runs/v7 denver:Mohammad/vla/datasets /media/$USER/<drive>/g1_vla/
```
Other folders in `~/Mohammad` on denver (outside this project) are not covered by this repository.

## 10. Next steps

1. **Proposed, not started (NOTES step 64):** fine-tune a VLA to do the inspection tasks from a sentence, with the RL
   policies as teachers. Start with the switch only and go on only if it turns it in at least 80% of tries.
2. Connect the sentence planner to the round (less useful if the VLA is done).
3. World action models: the user's team lead asked about them; looking at which open ones fit two A40 cards was
   offered and postponed.
4. Choose the research question for the paper. "Fine-tune a VLA on RL demonstrations" is not new by itself.
5. Real robot: later. The robot-side code is shared with the simulator; camera calibration and logging scripts are in
   `scripts/real/`, the protocol in [docs/real_recording_protocol.md](docs/real_recording_protocol.md).

## 11. Continuing with Claude Code

- `CLAUDE.md` in the root is read automatically. Its denver rules (ssh, `pp_*` tmux names, shared GPUs, read-only Isaac)
  must be adapted on a new machine.
- The memory files are copied in `docs/claude_memory/`. To restore them, copy them to
  `~/.claude/projects/<project path with "/" replaced by "-">/memory/`.
- Start with: "Read HANDOFF.md and the status line at the top of NOTES.md, then tell me where we are."
