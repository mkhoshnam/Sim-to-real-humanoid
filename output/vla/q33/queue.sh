#!/bin/bash
# Step 33 (predictability ceiling + cross-engine): same-start replicates, frozen policies, no training.
# Shared job list, each lane takes the next job under flock. Usage: queue.sh <gpu>   (run in tmux pp_q33)
set -u
export PATH=$HOME/.local/bin:$PATH
GPU=$1
Q=output/vla/q33; S=$Q/reps; J=$Q/jobs.txt; I=output/vla/q31b2/runs
next_job() { flock $Q/jobs.lock bash -c "l=\$(head -1 $J); [ -n \"\$l\" ] && sed -i 1d $J; echo \$l"; }
while true; do
  L=$(next_job); [ -z "$L" ] && break
  set -- $L; ENG=$1; POL=$2; OBJ=$3; R=$4
  case $POL in
    v17b) RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real; CK=model_5400.pt; EXP=output/deploy/v17b5400;;
    v19c) RUN=logs/rsl_rl/g1_pick_place/2026-12-16_18-44-33_v19c_topple35; CK=model_6199.pt; EXP=output/deploy/v19c6199;;
  esac
  G=$(echo ${OBJ#*:} | python3 -c "import sys;print(''.join(str(round(float(x)*1000)) + 'x' for x in sys.stdin.read().split('x'))[:-1])")
  TAG=${POL}_${OBJ%%:*}${G}_s1
  OUT=$S/${ENG}_${TAG}_r$R
  echo "$(date +%T) gpu$GPU $ENG $TAG r$R"
  if [ $ENG = mj ]; then
    [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU uv run python scripts/vla/q24/mj_grasp_q31b.py --run $RUN --checkpoint $CK --object $OBJ --num_envs 128 --seed 1 --out $OUT > ${OUT}.log 2>&1
    rm -f ${OUT}_init.npz ${OUT}_init.json
  else
    [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU timeout 3600 scripts/isaac/run.sh scripts/isaac/run_policy.py --export $EXP --num_envs 128 --init_from $I/mj_${TAG}_init.npz --object $OBJ --trace ${OUT}_trace.npz --no_delay --latency 2 --frame_period 2 --nominal_colors --name q33_$(basename $OUT) > ${OUT}.log 2>&1
  fi
  [ -f ${OUT}_trace.npz ] && echo "  ok" || echo "  FAILED (see ${OUT}.log)"
done
echo "$(date +%T) gpu$GPU done"
