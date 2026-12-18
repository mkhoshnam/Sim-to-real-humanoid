# G1 + Dex3 pick-and-place (PPO, sim-to-real oriented)

**New machine or new collaborator: start with [HANDOFF.md](HANDOFF.md)** (status, rules, setup, what is not in git). The full lab notebook is [NOTES.md](NOTES.md).

The Unitree G1 with a Dex3 right hand picks a cube from a random spot and places it on a randomly placed plate. Object
positions come **only from the head depth camera**: there is no simulator-privileged information in the policy. See
[docs/DESIGN.md](docs/DESIGN.md) for the full input contract and the known gaps, and
[docs/CANDIDATES.md](docs/CANDIDATES.md) for the frozen policies, the step-by-step history and how to reproduce them.

Everything runs on `denver` (`~/Mohammad/pick_place`, separate `uv` env, mjlab 1.6.0 / MuJoCo Warp).

```bash
export PATH=$HOME/.local/bin:$PATH
uv sync                                   # create .venv
uv run python src/g1pp/assets/build_g1_dex3.py   # rebuild the G1+Dex3 MJCF (already done)

# train (2 GPUs, 2x4096 envs); logs in logs/rsl_rl/g1_pick_place/<date>_<run>/
tmux new -s pp_v1 "scripts/train.sh v1 0,1 --agent.max-iterations 6000"
uv run tensorboard --logdir logs/rsl_rl/g1_pick_place

# evaluate (perception noise + DR on): success/grasp/lift rates, videos with depth/mask inset, ONNX export
CUDA_VISIBLE_DEVICES=0 uv run python scripts/eval.py --run logs/rsl_rl/g1_pick_place/<run> --num_envs 512 --video 3 --export
```

Layout:
* `src/g1pp/robot.py`: G1+Dex3 model, actuators, hand synergy.
* `src/g1pp/perception.py`: depth + mask → object position. The **same code** runs on the robot.
* `src/g1pp/tasks/pick_place/`: env config, rewards, terminations, observations and actions.
* `scripts/dev/`: diagnostics (camera check, stand stability, grasp test, profiling).
