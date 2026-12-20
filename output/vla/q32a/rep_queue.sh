#!/bin/bash
# Step 32A: same-start MuJoCo replicates (v17b, seed 1, nominal settings) to measure the outcome-randomness ceiling.
export PATH=$HOME/.local/bin:$PATH
GPU=$1; shift
S=output/vla/q32a/reps
mkdir -p $S
for OBJ in "$@"; do
  G=$(echo ${OBJ#*:} | python3 -c "import sys;print(''.join(str(round(float(x)*1000)) + 'x' for x in sys.stdin.read().split('x'))[:-1])")
  for R in 1 2 3 4 5 6 7 8; do
    OUT=$S/mj_v17b_${OBJ%%:*}${G}_s1_r$R
    [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU uv run python scripts/vla/q24/mj_grasp_q31b.py --run logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real --checkpoint model_5400.pt --object $OBJ --num_envs 128 --seed 1 --out $OUT > ${OUT}.log 2>&1
    rm -f ${OUT}_init.npz ${OUT}_init.json
    echo "$(basename $OUT) $(grep -c RESULT ${OUT}.log)"
  done
done
echo "reps done"
