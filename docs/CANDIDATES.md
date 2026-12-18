# G1 + Dex3 pick-and-place: frozen candidates, how we got here, how to use them

Status 2026-12-12. Everything is in simulation; nothing has run on the real robot yet.
Project root on `denver`: `~/Mohammad/pick_place`. Backup: `~/Mohammad/pick_place_backups/2026-12-12_candidates/`
(same layout as the project; this file is copied there as `00_README_BACKUP.md`). Full day-by-day log: `NOTES.md`.

## 1. The task and the one hard rule

A Unitree G1 humanoid with a Dex3 right hand stands at a table, picks up an object (cube, later also cylinders) and
places it on a plate. Object and plate positions are random; a person or stick may push the object away while the
robot reaches.

**Hard rule:** the policy (actor) only gets what the real robot has: joint encoders (position, velocity), the pelvis
IMU (gyro + accelerometer, turned into a gravity direction by `src/g1pp/imu.py`), its own last action, and object
positions estimated from the head D435 camera by colour thresholding + depth (`src/g1pp/perception.py`, the same
code runs on the robot). Nothing from the simulator reaches the actor, not even with noise. Simulator state is used
only for the critic (training only), rewards, world randomisation and scoring. Input table: `docs/DESIGN.md`.

Actor: 63 inputs (joint pos 17, joint vel 17, IMU 6, last action 10, camera objects 13), 10 outputs (9 arm/waist
targets, rate-limited, + 1 hand open/close value), 50 Hz.

## 2. The frozen candidates (never modify, move or delete; new work starts from copies)

Paths below are under `logs/rsl_rl/g1_pick_place/` unless they start with `output/`. SHA-256 (first 16 hex) in
`NOTES.md` section 2h and in `SHA256SUMS` of the backup.

| # | Candidate | Use it for | Key results (same-session comparisons) |
|---|---|---|---|
| 1 | **v17b `model_5400`** (MLP) — `2026-12-11_21-42-35_v17b_real/` | **Lead candidate for the real robot.** Deploy package: `output/deploy/v17b5400/` (policy.onnx, deploy_spec.json, safety_cfg.json, checksums) | Isaac (2×64, cube pushed): clean 119/128, noisy 94/128. MuJoCo pushed 76–82%, static 77–81%, realism world ~50%. Safety monitor calibrated and fault-tested in sim |
| 2 | **GRU `model_6199`** (memory policy) — `2026-12-12_06-35-19_gru_ft_lr1e-5/` (+ `export_6199/`) | Memory research, not the robot yet | Best in MuJoCo (pushed 82.0 vs 78.6, realism world 53.1 vs 49.5, "not lifted" 4.7 vs 8.3%) but worse in Isaac (clean 100 vs 119, noisy 80 vs 94). No safety calibration |
| 3 | v15 `model_4799` — `2026-12-11_14-03-05_v15_bodysafe/` | Previous final; reference for reproductions | MuJoCo pushed 76–77%, static 78%; Isaac clean 85–86%, noisy 66%. Safety cfg `output/dev/safety/safety_cfg_v15.json` |
| 4 | v13 `model_4400` — `2026-12-05_18-37-18_v13/` | Fallback (first policy for a moving cube) | MuJoCo pushed 78–82% |
| 5 | v12 `model_3800` — `2026-12-05_12-04-36_v12/` | Fallback for a static cube (60 inputs: no cube velocity) | Isaac clean ~81–84% |
| — | Needed to reproduce the above | `2026-12-11_20-19-37_v17_real/model_5000.pt` (start of v17b), `2026-12-12_04-52_gru_distill_v17b/model_5400.pt` (start of every GRU run), `v13_init/` (v12 grown to 63 inputs), `2026-12-05_08-58-09_v11b/export/deploy_spec.json` (colour ranges for the Isaac tests) | |

Each run folder holds the checkpoint (`model_N.pt`), its deployable export (`export*/policy.onnx` +
`deploy_spec.json`, the full input/output contract) and the training config (`params/`).

## 3. How we got here, step by step

1. **v1–v4 (2026-12-04):** reward design. v1 exploited (pushed the cube onto the plate), v2 learned to carry but
   hovered, v3 first success (98% on a narrow layout but jerky), v4 wide layout 95%.
2. **v6–v8b:** robot-realistic control: joint speed limits, 2–20 ms command delay, natural arm start poses
   (hanging / ready); then **actor inputs switched to raw sensors only** (rendered colour + depth → camera model →
   colour masks; IMU → gravity estimator). First Isaac zero-shot test (v6): 89% clean.
3. **v9–v11b:** robustness: camera auto-exposure model, lighting randomisation, balance-controller emulation, grasp
   randomisation (friction, contact softness, finger gains), camera mount residual after hand-eye calibration
   (`src/g1pp/calib.py`, `scripts/real/calibrate_camera.py`), arm target interpolation at 500 Hz like the robot.
4. **v12:** centred grasp, pale-cube colours; static-cube final (frozen).
5. **v13:** **moving cube**: a force-limited pusher (hand or stick, visible to the camera) moves the cube while the
   robot reaches; actor gets cube velocity from consecutive camera estimates (63 inputs). Frozen fallback.
6. **v15:** penalties for arm-body contact and saturated torque; safety monitor (`src/g1pp/safety.py`) calibrated
   and fault-tested in sim. Previous final (frozen). v14 (timing) and v16 (pusher clearance) changed nothing.
7. **v17 / v17b (2026-12-11):** "realism world": camera exposure lag, motion blur, depth warp; blocks and cylinders
   4–7 cm, plates 12–20 cm; the held object can slip mid-carry. v17 crashed (NaN from a rare physics blow-up; fixed in
   `mdp/pusher.py`), v17b continued it. **v17b `model_5400` beat v15 in every same-session Isaac test → lead.**
8. **Grasp diagnosis:** the main remaining failure ("not lifted", 8–12%) is a shallow fingertip grasp that slips out
   early in the lift with no retry (`scripts/dev/check_grasp_fail.py`).
9. **v18 (negative):** penalties for closing too far out / losing the pinch. Not better → deleted.
10. **GRU memory policy (stage 4):** distilled v17b into a GRU (`scripts/dev/distill_gru.py`), then PPO fine-tune.
    The first fine-tune collapsed (learning rate 5e-4 too high; on resume the lr comes from the checkpoint's
    optimizer state); lr 1e-5 worked → GRU `model_6199`: better in MuJoCo, worse in Isaac (frozen as candidate 2).
11. **GRU + wider dynamics randomisation (negative):** narrowed the Isaac gap (clean 112 vs 119) but lost the MuJoCo
    gains → deleted.
12. **Robot-side prep:** `src/g1pp/runtime.py` (policy core: real inputs → joint targets, MLP or GRU), checked to be
    identical to the training env step by step (`scripts/dev/check_runtime.py`); camera/robot recording tools in
    `scripts/real/` with hardware-free tests (`tests/test_real_scripts.py`); recording protocol
    `docs/real_recording_protocol.md`. Missing for hardware: the Unitree SDK driver loop and the live camera loop.

## 4. How to use / reproduce (on denver, from the project root)

```bash
export PATH=$HOME/.local/bin:$PATH        # uv; the env is .venv (uv sync recreates it from uv.lock)
# GPU 1 only (GPU 0 belongs to another user); run long jobs in tmux sessions named pp_*
```

- **Evaluate in MuJoCo** (128 envs, ~1–4 min; pool seeds 1–3, one seed varies ±4 points):
  `CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_pusher.py --run logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real --checkpoint model_5400.pt --level 4 --num_envs 128 --seed 1 --out result.json`
  (`--level 0` static cube, `--clean` no sensor noise). Realism world: `scripts/dev/check_v17.py` (same arguments).
  The same scripts load GRU checkpoints automatically.
- **Evaluate in Isaac** (zero-shot, PhysX + RTX camera, ~10 min per 64 envs):
  `CUDA_VISIBLE_DEVICES=1 scripts/isaac/run.sh scripts/isaac/run_policy.py --export logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real/export --num_envs 64 --push_level 4 --self_collision --appearance_from logs/rsl_rl/g1_pick_place/2026-12-05_08-58-09_v11b/export/deploy_spec.json --seed 0 --name test`
  (add `--noise` for sensor noise). Isaac varies between sessions: compare policies within the same session.
- **Export a checkpoint** (ONNX + deploy spec; MLP or GRU):
  `uv run python scripts/export_policy.py --run <run dir> --checkpoint model_N.pt --out <run dir>/export_N`
- **Train** (new run dir, never overwrites): `TASK=<task id> scripts/train.sh <name> 1 [--agent.resume True --agent.load-run <run> --agent.load-checkpoint model_N.pt]`.
  Task ids: `G1-Dex3-PickPlace-Cam` (default world), `-V17` (realism world, v17b), `-V17-GRU` (GRU).
  Experiments that did not work stay available as opt-in tasks: `-V18` (grasp penalties), `-V17-GRU-DR` (dynamics DR).
- **Reproduce the GRU:** `scripts/dev/distill_gru.py --teacher_run <v17b run> --teacher_ckpt model_5400.pt`
  (300 it), copy its `model_5400.pt` with the optimizer lr set to 1e-5, then train task `-V17-GRU` from it with
  `--agent.algorithm.learning-rate 1e-5 --agent.algorithm.schedule fixed --agent.algorithm.entropy-coef 0.0`, 800 it.
- **Safety monitor:** `scripts/dev/check_safety.py` (calibrate / observe / inject faults); the v17b config is
  `output/deploy/v17b5400/safety_cfg.json`.
- **Robot-side checks without hardware:** `uv run python scripts/dev/check_runtime.py --export <export dir>`;
  `uv run python -m unittest tests/test_safety.py tests/test_camera_timing.py tests/test_real_scripts.py`.
- **Integrity:** `sha256sum -c SHA256SUMS` in the backup folder.

## 5. Where things are

| Path | What |
|---|---|
| `src/g1pp/robot.py`, `assets/g1_dex3/` | G1 + Dex3 model (MJCF built from MuJoCo Menagerie by `src/g1pp/assets/build_g1_dex3.py`), actuators, hand synergy |
| `src/g1pp/perception.py`, `imu.py`, `calib.py` | Shared sim/real sensing: colour masks + depth → object positions, gravity estimator, hand-eye calibration |
| `src/g1pp/safety.py`, `runtime.py` | Robot-side safety monitor and policy core |
| `src/g1pp/tasks/pick_place/` | Env config (`env_cfg.py`), rewards, observations, actions, events, pusher; task registration (`__init__.py`) |
| `scripts/train.sh`, `export_policy.py` | Training, export |
| `scripts/dev/` | Evaluations and diagnostics (`check_pusher`, `check_v17`, `check_grasp_fail`, `check_safety`, `check_runtime`, `distill_gru`, …) |
| `scripts/isaac/` | Isaac zero-shot test (`run_policy.py`, `run.sh`, robot USD conversion) |
| `scripts/real/` | Real-robot tools: D435 recorder, robot state logger, perception check on real frames, camera calibration |
| `output/deploy/v17b5400/` | Deploy package of the lead candidate |
| `output/dev/`, `output/isaac/` | Evaluation results behind the numbers above |
| `output/video/` | Milestone videos (MuJoCo and Isaac) |
| `NOTES.md` | Complete log: status, every run, every result, lessons |

Not in the backup (re-creatable): `.venv` (`uv sync`), `third_party/mujoco_menagerie` (public download), Isaac Lab
(installed separately, read-only), training event files.
