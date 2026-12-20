#!/bin/bash
# Step 32A queue (observability study; frozen policies; offline features only). Usage: queue.sh <gpu> <job list name>
set -u
export PATH=$HOME/.local/bin:$PATH
GPU=$1; LIST=$2
R=output/vla/q32a/runs
run_case() {  # pol obj seed lying
  local POL=$1 OBJ=$2 SEED=$3 LY=$4
  case $POL in
    v17b) RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real; CK=model_5400.pt; EXP=output/deploy/v17b5400;;
    v19c) RUN=logs/rsl_rl/g1_pick_place/2026-12-16_18-44-33_v19c_topple35; CK=model_6199.pt; EXP=output/deploy/v19c6199;;
  esac
  local G=$(echo ${OBJ#*:} | python3 -c "import sys;print(''.join(str(round(float(x)*1000)) + 'x' for x in sys.stdin.read().split('x'))[:-1])")
  local TAG=${POL}_${OBJ%%:*}${G}$([ $LY = 1 ] && echo _lying)_s${SEED}
  local MJF=""; local ISF=""
  [ $LY = 1 ] && MJF="--lying" && ISF="--object_lying"
  echo "$(date +%T) $TAG"
  [ -f $R/mj_${TAG}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU uv run python scripts/vla/q24/mj_grasp_q31b.py --run $RUN --checkpoint $CK --object $OBJ --num_envs 128 --seed $SEED --shape $MJF --out $R/mj_$TAG > $R/mj_$TAG.log 2>&1
  grep RESULT $R/mj_$TAG.log | cut -c1-80,200-330
  [ -f $R/is_${TAG}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU timeout 3600 scripts/isaac/run.sh scripts/isaac/run_policy.py --export $EXP --num_envs 128 --init_from $R/mj_${TAG}_init.npz --object $OBJ $ISF --trace $R/is_${TAG}_trace.npz --no_delay --latency 2 --frame_period 2 --nominal_colors --name q32a_is_$TAG > $R/is_$TAG.log 2>&1
  grep -E "^RESULT" $R/is_$TAG.log | cut -c1-120
  grep -l -E "Traceback" $R/is_$TAG.log $R/mj_$TAG.log 2>/dev/null
}
OBJS="cyl:0.046x0.070 cyl:0.046x0.058 cyl:0.054x0.070 cyl:0.054x0.058 box:0.046x0.046x0.070 box:0.054x0.054x0.058"
case $LIST in
  A) for o in $OBJS; do run_case v17b $o 1 0; done; run_case v17b cyl:0.046x0.070 1 1; run_case v17b cyl:0.054x0.058 1 1;;
  B) for o in $OBJS; do run_case v17b $o 2 0; done; run_case v19c cyl:0.046x0.070 2 0; run_case v19c cyl:0.046x0.058 2 0;;
esac
echo "$(date +%T) lane $LIST done"
