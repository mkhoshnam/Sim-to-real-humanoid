#!/bin/bash
# Step 34C outcome test: does a settled standing start (--presettle 0.5 in both engines) reduce per-trial cross-engine
# disagreement? v17b 5400, seed-1 layouts, cyl 46x70 and cyl 54x58, 3 runs per engine. MuJoCo with the 34B matched flags
# writes the settled start file (r1); Isaac starts from it, settles 0.5 s itself with the same arm target, encoder start.
# Usage: c_settle_grasp.sh <gpu>
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
G=$1; S=output/vla/q34/settle; mkdir -p $S
RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real
for T in cyl46x70 cyl54x58; do
  case $T in cyl46x70) OBJ=cyl:0.046x0.070;; cyl54x58) OBJ=cyl:0.054x0.058;; esac
  for r in 1 2 3; do
    O=$S/mj_settle_v17b_${T}_s1_r$r
    [ -f ${O}_trace.npz ] || CUDA_VISIBLE_DEVICES=$G uv run python scripts/vla/q24/mj_grasp_q31b.py --run $RUN --checkpoint model_5400.pt \
      --object $OBJ --num_envs 128 --seed 1 --no_finger_offset --plain_hold --obj_inertia --presettle 0.5 --out $O > $O.log 2>&1
    echo "$(date +%T) mj $T r$r $(test -s ${O}_trace.npz && echo ok || echo MISSING)"
    [ $r = 1 ] || rm -f ${O}_init.npz ${O}_init.json
  done
  for r in 1 2 3; do
    O=$S/is_settle_v17b_${T}_s1_r$r
    [ -f ${O}_trace.npz ] || CUDA_VISIBLE_DEVICES=$G timeout 3600 scripts/isaac/run.sh scripts/isaac/run_policy.py \
      --export output/deploy/v17b5400 --num_envs 128 --init_from $S/mj_settle_v17b_${T}_s1_r1_init.npz --object $OBJ \
      --trace ${O}_trace.npz --no_delay --latency 2 --frame_period 2 --nominal_colors --presettle 0.5 --start_arm_from_encoder \
      --name q34c_$(basename $O) > $O.log 2>&1
    echo "$(date +%T) is $T r$r $(test -s ${O}_trace.npz && echo ok || echo MISSING)"
  done
done
echo "$(date +%T) settle grasp done"
