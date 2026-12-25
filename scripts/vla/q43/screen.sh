#!/bin/bash
# Step 43 screen (rules: NOTES step43, step 5). Job line: <engine mj|is> <policy> <object tag> <seed>
#   screen.sh add                 write the 96 jobs (MuJoCo v17b first: its start files are shared by all other runs)
#   screen.sh <gpu> <lane>        work through the list
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
Q=output/vla/q43; J=$Q/jobs.txt; R=$Q/runs; mkdir -p $R
declare -A OBJ=([cyl46x70]=cyl:0.046x0.070 [cyl46x58]=cyl:0.046x0.058 [cyl54x58]=cyl:0.054x0.058 [box46x46x70]=box:0.046x0.046x0.070)
ORDER="cyl46x70 cyl46x58 cyl54x58 box46x46x70"
L=logs/rsl_rl/g1_pick_place
declare -A RUN=([v17b]=$L/2026-12-11_21-42-35_v17b_real [v19c]=$L/2026-12-16_18-44-33_v19c_topple35
                [v20a]=$(ls -d $L/*_v20a_upright 2>/dev/null | tail -1) [v20b]=$(ls -d $L/*_v20b_upright_shape 2>/dev/null | tail -1))
declare -A CK=([v17b]=model_5400.pt [v19c]=model_6199.pt [v20a]=model_6199.pt [v20b]=model_6199.pt)
declare -A EXP=([v17b]=output/deploy/v17b5400 [v19c]=output/deploy/v19c6199 [v20a]=${RUN[v20a]}/export [v20b]=${RUN[v20b]}/export)
if [ "$1" = add ]; then
  : > $J
  for e in mj is; do for p in v17b v19c v20a v20b; do for sd in 24 25 26; do for t in $ORDER; do echo "$e $p $t $sd" >> $J; done; done; done; done
  wc -l < $J; exit 0
fi
GPU=$1; LANE=$2
next_job() { flock $Q/jobs.lock bash -c "l=\$(head -1 $J); [ -n \"\$l\" ] && sed -i 1d $J; echo \$l"; }
while true; do
  LINE=$(next_job); [ -z "$LINE" ] && break
  set -- $LINE; E=$1; P=$2; T=$3; SEED=$4
  OUT=$R/${P}_${E}_${T}_s${SEED}
  [ -f ${OUT}_trace.npz ] && continue
  INIT=$R/v17b_mj_${T}_s${SEED}_init.npz
  echo "$(date +%T) gpu$GPU lane$LANE $E $P $T s$SEED"
  if [ $E = is ]; then
    for i in $(seq 360); do [ -f $INIT ] && break; sleep 10; done
    CMD="scripts/isaac/run.sh scripts/isaac/run_policy.py --export ${EXP[$P]} --num_envs 128 --seed $SEED --init_from $INIT \
--object ${OBJ[$T]} --trace ${OUT}_trace.npz --no_delay --latency 2 --frame_period 2 --nominal_colors --speed 0.75 \
--name q43_$(basename $OUT)"
    TO=3600
  else
    CMD="uv run python scripts/vla/q24/mj_grasp_q31b.py --run ${RUN[$P]} --checkpoint ${CK[$P]} --object ${OBJ[$T]} \
--num_envs 128 --seed $SEED --speed 0.75 --no_finger_offset --plain_hold --obj_inertia --out $OUT"
    TO=1800
  fi
  echo "CMD: $CMD" > ${OUT}.log
  CUDA_VISIBLE_DEVICES=$GPU timeout $TO $CMD >> ${OUT}.log 2>&1 || echo "FAILED $E $P $T s$SEED"
  [ -f ${OUT}_trace.npz ] || echo "FAILED (no trace) $E $P $T s$SEED"
  { [ $E = mj ] && [ $P = v17b ]; } || rm -f ${OUT}_init.npz ${OUT}_init.json
done
echo "$(date +%T) lane done gpu$GPU lane$LANE"
