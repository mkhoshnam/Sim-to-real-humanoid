#!/usr/bin/env bash
# Many inspection rounds in parallel processes, merged into one result.
# Usage (on denver): scripts/inspect/rounds.sh <walk run dir> <name> <first seed> <processes> <rounds each> [--press ...]
set -e
cd "$(dirname "$0")/../.."
export PATH=$HOME/.local/bin:$PATH
RUN=$1 NAME=$2 SEED=$3 P=$4 N=$5; shift 5
mkdir -p output/inspect/rounds/log
for i in $(seq 0 $((P - 1))); do
  OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=$((i % 2)) uv run python scripts/inspect/approach.py --run "$RUN" \
    --seed $((SEED + i * N)) --episodes "$N" --name "$NAME.part$i" "$@" > output/inspect/rounds/log/$NAME.$i.log 2>&1 &
done
wait
uv run python scripts/inspect/merge_rounds.py "$NAME"
