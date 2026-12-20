#!/bin/bash
# Step 33: start-state sensitivity. MuJoCo v17b seed 1, object start shifted by D mm (random direction, jitter seed K).
# Shared job list under flock. Usage: jit_queue.sh <gpu> <lane name>
set -u
export PATH=$HOME/.local/bin:$PATH
GPU=$1
Q=output/vla/q33; S=$Q/jit; J=$Q/jit_jobs.txt
mkdir -p $S
next_job() { flock $Q/jit_jobs.lock bash -c "l=\$(head -1 $J); [ -n \"\$l\" ] && sed -i 1d $J; echo \$l"; }
tag() {  # cyl:0.046x0.070 -> cyl46x70
  python3 -c "import sys; k, d = sys.argv[1].split(':'); print(k + 'x'.join(str(round(float(x) * 1000)) for x in d.split('x')))" "$1"
}
while true; do
  L=$(next_job); [ -z "$L" ] && break
  set -- $L; OBJ=$1; D=$2; K=$3
  T=$(tag $OBJ)
  case $T in cyl46x70|cyl54x58|cyl46x58|box46x46x70) ;; *) echo "bad tag $T"; exit 1;; esac
  OUT=$S/mj_v17b_${T}_s1_d${D}_k$K
  [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU uv run python scripts/vla/q24/mj_grasp_q31b.py --run logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real --checkpoint model_5400.pt --object $OBJ --num_envs 128 --seed 1 --obj_jitter_mm $D --jitter_seed $K --out $OUT > ${OUT}.log 2>&1
  rm -f ${OUT}_init.npz ${OUT}_init.json
  [ -f ${OUT}_trace.npz ] && echo "$(date +%T) gpu$GPU $(basename $OUT) ok" || echo "$(date +%T) gpu$GPU $(basename $OUT) FAILED"
done
echo "$(date +%T) jit gpu$GPU $2 done"
