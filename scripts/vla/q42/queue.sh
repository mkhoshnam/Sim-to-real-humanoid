#!/bin/bash
# Step 42 job queue (protocol: output/vla/q42/protocol.md). Frozen v17b 5400 is only read.
# A job line: <domain> <arm> <object tag> <seed>     domain: nom isaac P1..P5   arm: orig cal sense cmd both velpred
# Add jobs:  bash scripts/vla/q42/queue.sh add <domain> <arm> <seed>...
# Lanes:     bash scripts/vla/q42/queue.sh <gpu> <lane>     (exits when the list is empty)
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
Q=output/vla/q42; J=$Q/jobs.txt; R=$Q/runs
mkdir -p $R $Q/replay
declare -A OBJ=([cyl46x70]=cyl:0.046x0.070 [cyl46x58]=cyl:0.046x0.058 [cyl54x58]=cyl:0.054x0.058 [box46x46x70]=box:0.046x0.046x0.070)
ORDER="cyl46x70 cyl46x58 cyl54x58 box46x46x70"
declare -A PERT=([nom]="" [P1]="kd=3" [P2]="kp=0.5" [P3]="delay=20" [P4]="kp=0.7,kd=1.5,delay=10" [P5]="hand_kp=0.4")
RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real; CK=model_5400.pt; EXP=output/deploy/v17b5400
if [ "$1" = add ]; then
  D=$2; A=$3; shift 3
  for sd in "$@"; do for t in $ORDER; do echo "$D $A $t $sd" >> $J; done; done
  wc -l < $J; exit 0
fi
GPU=$1; LANE=$2
next_job() { flock $Q/jobs.lock bash -c "l=\$(head -1 $J); [ -n \"\$l\" ] && sed -i 1d $J; echo \$l"; }
while true; do
  L=$(next_job); [ -z "$L" ] && break
  set -- $L; D=$1; A=$2; T=$3; SEED=$4
  OUT=$R/${D}_${A}_${T}_s${SEED}
  [ -f ${OUT}_trace.npz ] && continue
  echo "$(date +%T) gpu$GPU lane$LANE $D $A $T s$SEED"
  EXTRA=""
  if [ $A = cal ]; then
    SRC=output/vla/q40/full/v17b_mj_base_${T}_s${SEED}_r1
    RP=$Q/replay/${T}_s${SEED}.npz
    [ -f $RP ] || { echo "FAILED (no replay file) $RP"; continue; }
    EXTRA="--replay $RP --free_space"
  elif [ $A != orig ]; then
    [ -f $Q/models/$D.npz ] || { echo "FAILED (no model) $D"; continue; }
    EXTRA="--match $Q/models/$D.npz --match_mode $A"
  fi
  if [ $D = isaac ]; then
    if [ $A = cal ]; then INIT=${SRC}_init.npz; else INIT=$R/nom_orig_${T}_s${SEED}_init.npz; fi
    until [ -f $INIT ]; do sleep 10; done
    CMD="scripts/isaac/run.sh scripts/isaac/run_policy.py --export $EXP --num_envs 128 --seed $SEED --init_from $INIT \
--object ${OBJ[$T]} --trace ${OUT}_trace.npz --no_delay --latency 2 --frame_period 2 --nominal_colors --speed 0.75 $EXTRA \
--name q42_$(basename $OUT)"
    TO=3600
  else
    P=""; [ -z "${PERT[$D]}" ] || P="--perturb ${PERT[$D]}"
    CMD="uv run python scripts/vla/q24/mj_grasp_q31b.py --run $RUN --checkpoint $CK --object ${OBJ[$T]} --num_envs 128 \
--seed $SEED --speed 0.75 --no_finger_offset --plain_hold --obj_inertia $P $EXTRA --out $OUT"
    TO=1800
  fi
  echo "CMD: $CMD" > ${OUT}.log
  CUDA_VISIBLE_DEVICES=$GPU timeout $TO $CMD >> ${OUT}.log 2>&1 || echo "FAILED $D $A $T s$SEED"
  [ -f ${OUT}_trace.npz ] || echo "FAILED (no trace) $D $A $T s$SEED"
  { [ $D = nom ] && [ $A = orig ]; } || rm -f ${OUT}_init.npz ${OUT}_init.json
done
echo "$(date +%T) lane done gpu$GPU lane$LANE"
