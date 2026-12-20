#!/bin/bash
# Step 31B.2 queue: lane <gpu> <policy> ; run from ~/Mohammad/pick_place in tmux pp_q31b2
set -u
export PATH=$HOME/.local/bin:$PATH
GPU=$1; POL=$2
R=output/vla/q31b2/runs
case $POL in
  v17b) RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real; CK=model_5400.pt; EXP=output/deploy/v17b5400; ISREP=1;;
  v19c) RUN=logs/rsl_rl/g1_pick_place/2026-12-16_18-44-33_v19c_topple35; CK=model_6199.pt; EXP=output/deploy/v19c6199; ISREP=0;;
  repro)
    for s in 0 1; do
      [ -f output/isaac/q31b2_repro_v15_push4_clean_v11bcol_selfcol_s$s.json ] && continue
      echo "$(date +%T) repro v15 s$s"
      CUDA_VISIBLE_DEVICES=$GPU timeout 2400 scripts/isaac/run.sh scripts/isaac/run_policy.py --export logs/rsl_rl/g1_pick_place/2026-12-11_14-03-05_v15_bodysafe/export --num_envs 64 --push_level 4 --self_collision --appearance_from logs/rsl_rl/g1_pick_place/2026-12-05_08-58-09_v11b/export/deploy_spec.json --seed $s --name q31b2_repro_v15_push4_clean_v11bcol_selfcol_s$s > $R/repro_s$s.log 2>&1
      grep RESULT $R/repro_s$s.log | cut -c1-200
    done
    exit 0;;
esac
for OBJ in cyl:0.046x0.070 cyl:0.054x0.058 cyl:0.046x0.058 cyl:0.054x0.070 box:0.046x0.046x0.070 box:0.054x0.054x0.058; do
  G=$(echo ${OBJ#*:} | python3 -c "import sys;print(''.join(str(round(float(x)*1000)) + 'x' for x in sys.stdin.read().split('x'))[:-1])")
  TAG=${POL}_${OBJ%%:*}${G}_s1
  echo "$(date +%T) $TAG"
  for OUT in $R/mj_$TAG $R/rep/mj_$TAG; do
    [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU uv run python scripts/vla/q24/mj_grasp_q31b.py --run $RUN --checkpoint $CK --object $OBJ --num_envs 128 --seed 1 --out $OUT > ${OUT}.log 2>&1
    grep RESULT ${OUT}.log | cut -c1-260
  done
  ISO=$R/is_$TAG; [ $ISREP = 1 ] && ISO="$ISO $R/rep/is_$TAG"
  for OUT in $ISO; do
    [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU timeout 3600 scripts/isaac/run.sh scripts/isaac/run_policy.py --export $EXP --num_envs 128 --init_from $R/mj_${TAG}_init.npz --object $OBJ --trace ${OUT}_trace.npz --no_delay --latency 2 --frame_period 2 --nominal_colors --name q31b2_$(basename $(dirname $OUT))_$(basename $OUT) > ${OUT}.log 2>&1
    grep RESULT ${OUT}.log | cut -c1-200
  done
done
echo "$(date +%T) lane $POL done"
