#!/bin/bash
# Step 34A diagnostic: hold the start pose for 1 s from identical starts (no policy), MuJoCo vs Isaac.
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
H=output/vla/q34/hold; mkdir -p $H
I=output/vla/q31b2/runs/mj_v17b_cyl46x70_s1_init.npz
RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real
if [ "$1" = mj ]; then
  CUDA_VISIBLE_DEVICES=0 uv run python scripts/vla/q24/mj_grasp_q31b.py --run $RUN --checkpoint model_5400.pt --object cyl:0.046x0.070 \
    --num_envs 128 --seed 1 --hold --seconds 1 --out $H/mj_hold_def > $H/mj_hold_def.log 2>&1; echo "mj def rc=$?"
  CUDA_VISIBLE_DEVICES=0 uv run python scripts/vla/q24/mj_grasp_q31b.py --run $RUN --checkpoint model_5400.pt --object cyl:0.046x0.070 \
    --num_envs 128 --seed 1 --hold --seconds 1 --no_finger_offset --plain_hold --obj_inertia --out $H/mj_hold_b5 > $H/mj_hold_b5.log 2>&1; echo "mj b5 rc=$?"
else
  for v in def enc; do
    F=""; [ $v = enc ] && F="--start_arm_from_encoder"
    CUDA_VISIBLE_DEVICES=1 timeout 1800 scripts/isaac/run.sh scripts/isaac/run_policy.py --export output/deploy/v17b5400 --num_envs 128 \
      --init_from $I --object cyl:0.046x0.070 --trace $H/is_hold_$v.npz --no_delay --latency 2 --frame_period 2 --nominal_colors \
      --seconds 1 --hold $F --name q34_hold_$v > $H/is_hold_$v.log 2>&1; echo "is $v rc=$?"
  done
fi
