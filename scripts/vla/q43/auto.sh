#!/bin/bash
# Step 43: wait for both fine-tunes, export them, run the registered screen on both GPUs, score it.
set -u
cd "$HOME/Mohammad/pick_place"
export PATH=$HOME/.local/bin:$PATH
Q=output/vla/q43; L=logs/rsl_rl/g1_pick_place
until grep -q Q43_TRAIN_DONE $Q/train_queue.log; do sleep 60; done
A=$(ls -d $L/*_v20a_upright | tail -1); B=$(ls -d $L/*_v20b_upright_shape | tail -1)
for R in $A $B; do
  [ -f $R/model_6199.pt ] || { echo "SCREEN_ABORT: no model_6199 in $R"; exit 1; }
  CUDA_VISIBLE_DEVICES=0 uv run python scripts/export_policy.py --run $R --checkpoint model_6199.pt > $Q/export_$(basename $R).log 2>&1 \
    || { echo "SCREEN_ABORT: export failed for $R"; exit 1; }
done
bash scripts/vla/q43/screen.sh add
for lane in "0 0" "1 0" "0 1" "1 1"; do
  bash scripts/vla/q43/screen.sh $lane > $Q/lane_${lane// /}.log 2>&1 &
  sleep 45
done
wait
echo "$(date -Is) SCREEN_DONE failed=$(cat $Q/lane_*.log | grep -c FAILED)"
OMP_NUM_THREADS=4 uv run python scripts/vla/q43/analyze.py > $Q/analyze.log 2>&1 && echo "$(date -Is) SCORED"
