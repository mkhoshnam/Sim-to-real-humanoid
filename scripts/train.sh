#!/usr/bin/env bash
# Usage: [TASK=<task id>] scripts/train.sh <run_name> <gpus e.g. "0,1" or "0"> [extra mjlab train args...]
# Runs PPO training for G1-Dex3-PickPlace-Cam; logs to logs/rsl_rl/g1_pick_place/<date>_<run_name>/
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
RUN=$1; GPUS=$2; shift 2
mkdir -p logs/console
CUDA_VISIBLE_DEVICES=$GPUS uv run train "${TASK:-G1-Dex3-PickPlace-Cam}" --env.scene.num-envs 4096 --gpu-ids all \
  --agent.run-name "$RUN" --agent.seed 1 "$@" 2>&1 | tee "logs/console/$RUN.log"
