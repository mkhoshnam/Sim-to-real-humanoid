#!/bin/bash
# Step 32A exploratory: closure gate (grip held open until FK site within D of the camera estimate), MuJoCo, v17b, seed 1.
export PATH=$HOME/.local/bin:$PATH
GPU=$1; D=$2
S=output/vla/q32a/gate
mkdir -p $S
for OBJ in cyl:0.046x0.070 cyl:0.046x0.058 cyl:0.054x0.058 box:0.046x0.046x0.070; do
  G=$(echo ${OBJ#*:} | python3 -c "import sys;print(''.join(str(round(float(x)*1000)) + 'x' for x in sys.stdin.read().split('x'))[:-1])")
  for R in a b; do
    OUT=$S/mj_v17b_${OBJ%%:*}${G}_g${D/./}_s1_$R
    [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU uv run python scripts/vla/q24/mj_grasp_q31b.py --run logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real --checkpoint model_5400.pt --object $OBJ --num_envs 128 --seed 1 --close_gate $D --out $OUT > ${OUT}.log 2>&1
    echo "$(basename $OUT) $(grep RESULT ${OUT}.log | python3 -c 'import sys,json;d=json.loads(sys.stdin.read()[7:]);print(d["success_ever"],d["kept"],d["carried_ever"],d["fell"])' 2>&1 | tail -1)"
  done
done
echo "gate $D done"
