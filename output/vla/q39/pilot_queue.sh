#!/bin/bash
# Step 39 function pilot (not part of any test): can the frozen ancestors v15 4799 and v13 4400 run the grasp task in both
# engines? Base settings only (no rate or speed change, so no change effect is seen before the protocol is frozen),
# pilot-only layout seed 90, one run, four objects, both engines; v17b 5400 alongside for comparison. Same flags as Step 37.
# Frozen policies are only read. Make the list: bash output/vla/q39/pilot_queue.sh make   Lanes: ... <gpu> <lane>
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
Q=output/vla/q39/pilot; J=$Q/jobs.txt
tag() { python3 -c "import sys; k, d = sys.argv[1].split(':'); print(k + 'x'.join(str(round(float(x) * 1000)) for x in d.split('x')))" "$1"; }
OBJS="cyl:0.046x0.070 cyl:0.046x0.058 cyl:0.054x0.058 box:0.046x0.046x0.070"
POLS="v17b v15 v13"; SEED=90
if [ "$1" = make ]; then
  mkdir -p $Q; : > $J
  for o in $OBJS; do echo "v17b mj $o" >> $J; done
  for p in v15 v13; do for o in $OBJS; do echo "$p mj $o" >> $J; done; done
  for p in $POLS; do for o in $OBJS; do echo "$p is $o" >> $J; done; done
  wc -l $J; exit 0
fi
GPU=$1; LANE=$2
next_job() { flock $Q/jobs.lock bash -c "l=\$(head -1 $J); [ -n \"\$l\" ] && sed -i 1d $J; echo \$l"; }
while true; do
  L=$(next_job); [ -z "$L" ] && break
  set -- $L; POL=$1; ENG=$2; OBJ=$3
  echo "$(date +%T) gpu$GPU lane$LANE pilot $POL $ENG base $OBJ r1 s$SEED -"
  T=$(tag $OBJ)
  case $POL in
    v17b) RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real; CK=model_5400.pt; EXP=output/deploy/v17b5400;;
    v15) RUN=logs/rsl_rl/g1_pick_place/2026-12-11_14-03-05_v15_bodysafe; CK=model_4799.pt; EXP=$RUN/export;;
    v13) RUN=logs/rsl_rl/g1_pick_place/2026-12-05_18-37-18_v13; CK=model_4400.pt; EXP=$RUN/export;;
    *) echo "bad policy $POL"; exit 1;;
  esac
  INIT=$Q/v17b_mj_base_${T}_s${SEED}_r1_init.npz
  OUT=$Q/${POL}_${ENG}_base_${T}_s${SEED}_r1
  if [ $ENG = mj ]; then
    CMD="uv run python scripts/vla/q24/mj_grasp_q31b.py --run $RUN --checkpoint $CK --object $OBJ --num_envs 128 --seed $SEED \
--speed 0.75 --no_finger_offset --plain_hold --obj_inertia --out $OUT"
    if [ ! -f ${OUT}_trace.npz ]; then
      echo "CMD: $CMD" > ${OUT}.log
      CUDA_VISIBLE_DEVICES=$GPU timeout 1800 $CMD >> ${OUT}.log 2>&1 || echo "FAILED $POL $ENG $T"
    fi
  else
    until [ -f $INIT ] && [ -f $Q/v17b_mj_base_${T}_s${SEED}_r1_trace.npz ]; do sleep 10; done
    CMD="scripts/isaac/run.sh scripts/isaac/run_policy.py --export $EXP --num_envs 128 --seed $SEED --init_from $INIT \
--object $OBJ --trace ${OUT}_trace.npz --no_delay --latency 2 --frame_period 2 --nominal_colors --speed 0.75 \
--name q39_pilot_$(basename $OUT)"
    if [ ! -f ${OUT}_trace.npz ]; then
      echo "CMD: $CMD" > ${OUT}.log
      CUDA_VISIBLE_DEVICES=$GPU timeout 3600 $CMD >> ${OUT}.log 2>&1 || echo "FAILED $POL $ENG $T"
    fi
  fi
  [ -f ${OUT}_trace.npz ] || echo "FAILED (no trace) $POL $ENG $T"
done
echo "$(date +%T) lane done gpu$GPU lane$LANE"
