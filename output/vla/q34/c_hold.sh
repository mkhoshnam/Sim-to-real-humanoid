#!/bin/bash
# Step 34C: no-contact, no-policy hold of the start pose for 1 s from identical starts (cyl 46x70 layouts, seed 1).
# Variants change one engine setting at a time to locate the arm / body response difference.
# Usage: c_hold.sh <gpu> mj|is
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
G=$1; H=output/vla/q34/hold; mkdir -p $H
I=output/vla/q31b2/runs/mj_v17b_cyl46x70_s1_init.npz
RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real
B5="--no_finger_offset --plain_hold --obj_inertia"
mj() {  # name, extra flags
  [ -f $H/mj_hold_$1_trace.npz ] && return
  CUDA_VISIBLE_DEVICES=$G uv run python scripts/vla/q24/mj_grasp_q31b.py --run $RUN --checkpoint model_5400.pt \
    --object cyl:0.046x0.070 --num_envs 128 --seed 1 --hold --seconds 1 $B5 ${@:2} --out $H/mj_hold_$1 > $H/mj_hold_$1.log 2>&1
  echo "$(date +%T) mj $1 rc=$?"
}
is() {
  [ -f $H/is_hold_$1.npz ] && return
  CUDA_VISIBLE_DEVICES=$G timeout 1800 scripts/isaac/run.sh scripts/isaac/run_policy.py --export output/deploy/v17b5400 \
    --num_envs 128 --init_from $I --object cyl:0.046x0.070 --trace $H/is_hold_$1.npz --no_delay --latency 2 --frame_period 2 \
    --nominal_colors --seconds 1 --hold ${@:2} --name q34c_hold_$1 > $H/is_hold_$1.log 2>&1
  echo "$(date +%T) is $1 rc=$?"
}
if [ "$2" = mj ]; then
  mj b5props --dump_props $H/props_mujoco.json
  mj b5euler --mj_integrator euler
  mj b5it50 --mj_iterations 50
else
  is encprops --start_arm_from_encoder --dump_props $H/props_isaac.json
  is encit32 --start_arm_from_encoder --solver_iters 32,16
  is encdamp0 --start_arm_from_encoder --body_damping 0,0
  is encit32damp0 --start_arm_from_encoder --solver_iters 32,16 --body_damping 0,0
fi
echo "$(date +%T) c_hold $2 done"
