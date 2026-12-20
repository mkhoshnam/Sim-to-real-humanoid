#!/bin/bash
# Step 34C: hold test from a settled standing start (--presettle 0.5 in both engines). MuJoCo first (writes the settled
# start file), then Isaac from that file. Also a MuJoCo repeat from the settled file is not possible (MuJoCo resets by seed),
# so MuJoCo presettle is deterministic from the same seed.
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
H=output/vla/q34/hold
RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real
CUDA_VISIBLE_DEVICES=0 uv run python scripts/vla/q24/mj_grasp_q31b.py --run $RUN --checkpoint model_5400.pt --object cyl:0.046x0.070 \
  --num_envs 128 --seed 1 --hold --seconds 1 --no_finger_offset --plain_hold --obj_inertia --presettle 0.5 \
  --out $H/mj_hold_b5settle > $H/mj_hold_b5settle.log 2>&1; echo "$(date +%T) mj b5settle rc=$?"
for v in encsettle defsettle; do
  F="--presettle 0.5"; [ $v = encsettle ] && F="$F --start_arm_from_encoder"
  CUDA_VISIBLE_DEVICES=1 timeout 1800 scripts/isaac/run.sh scripts/isaac/run_policy.py --export output/deploy/v17b5400 \
    --num_envs 128 --init_from $H/mj_hold_b5settle_init.npz --object cyl:0.046x0.070 --trace $H/is_hold_$v.npz --no_delay \
    --latency 2 --frame_period 2 --nominal_colors --seconds 1 --hold $F --name q34c_hold_$v > $H/is_hold_$v.log 2>&1
  echo "$(date +%T) is $v rc=$?"
done
