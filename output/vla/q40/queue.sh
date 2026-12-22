#!/bin/bash
# Step 40 (registered protocol: output/vla/q40/protocol.md, hash in NOTES.md #step40). Frozen policies v17b, V19c, v15,
# v13 x six settings (base; c13 = closing x1.3; o07 = opening x0.7; co = both; s06 / s085 = arm speed 0.6 / 0.85; base
# speed 0.75) x two engines x four objects x fresh layout seeds 13, 14, 15 x 2 runs, full feedback only (1,152 runs). Isaac starts from the v17b MuJoCo base run-1 start file of the same
# seed and object for every policy. Each run log starts with its command line. Frozen policies are only read.
# Make the list: bash output/vla/q40/queue.sh make      Lanes: bash output/vla/q40/queue.sh <gpu> <lane>
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
Q=output/vla/q40; J=$Q/jobs.txt
tag() { python3 -c "import sys; k, d = sys.argv[1].split(':'); print(k + 'x'.join(str(round(float(x) * 1000)) for x in d.split('x')))" "$1"; }
OBJS="cyl:0.046x0.070 cyl:0.046x0.058 cyl:0.054x0.058 box:0.046x0.046x0.070"
CONDS="base c13 o07 co s06 s085"; SEEDS="13 14 15"; POLS="v17b v19c v15 v13"
if [ "$1" = make ]; then
  mkdir -p $Q/full; : > $J
  for sd in $SEEDS; do for o in $OBJS; do echo "v17b mj base $o 1 $sd" >> $J; done; done
  for sd in $SEEDS; do for r in 1 2; do for p in $POLS; do for c in $CONDS; do for o in $OBJS; do for e in mj is; do
    [ "$p$e$c$r" = v17bmjbase1 ] || echo "$p $e $c $o $r $sd" >> $J; done; done; done; done; done; done
  wc -l $J; exit 0
fi
GPU=$1; LANE=$2
next_job() { flock $Q/jobs.lock bash -c "l=\$(head -1 $J); [ -n \"\$l\" ] && sed -i 1d $J; echo \$l"; }
while true; do
  L=$(next_job); [ -z "$L" ] && break
  set -- $L; POL=$1; ENG=$2; C=$3; OBJ=$4; R=$5; SEED=$6
  echo "$(date +%T) gpu$GPU lane$LANE full $POL $ENG $C $OBJ r$R s$SEED -"
  T=$(tag $OBJ)
  case $T in cyl46x70|cyl46x58|cyl54x58|box46x46x70) ;; *) echo "bad tag $T"; exit 1;; esac
  case $POL in
    v17b) RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real; CK=model_5400.pt; EXP=output/deploy/v17b5400;;
    v19c) RUN=logs/rsl_rl/g1_pick_place/2026-12-16_18-44-33_v19c_topple35; CK=model_6199.pt; EXP=output/deploy/v19c6199;;
    v15) RUN=logs/rsl_rl/g1_pick_place/2026-12-11_14-03-05_v15_bodysafe; CK=model_4799.pt; EXP=$RUN/export;;
    v13) RUN=logs/rsl_rl/g1_pick_place/2026-12-05_18-37-18_v13; CK=model_4400.pt; EXP=$RUN/export;;
    *) echo "bad policy $POL"; exit 1;;
  esac
  SP=0.75; CR=""; OR=""
  case $C in base) ;; c13) CR=1.3; OR=1.0;; o07) CR=1.0; OR=0.7;; co) CR=1.3; OR=0.7;; s06) SP=0.6;; s085) SP=0.85;;
    *) echo "bad cond $C"; exit 1;; esac
  INIT=$Q/full/v17b_mj_base_${T}_s${SEED}_r1_init.npz
  OUT=$Q/full/${POL}_${ENG}_${C}_${T}_s${SEED}_r$R
  if [ $ENG = mj ]; then
    RF=""; [ -z "$CR" ] || RF="--close_rate $CR --open_rate $OR"
    CMD="uv run python scripts/vla/q24/mj_grasp_q31b.py --run $RUN --checkpoint $CK --object $OBJ --num_envs 128 --seed $SEED \
--speed $SP $RF --no_finger_offset --plain_hold --obj_inertia --out $OUT"
    if [ ! -f ${OUT}_trace.npz ]; then
      echo "CMD: $CMD" > ${OUT}.log
      CUDA_VISIBLE_DEVICES=$GPU timeout 1800 $CMD >> ${OUT}.log 2>&1 || echo "FAILED $POL $ENG $C $T r$R s$SEED"
    fi
    [ "$C$R" = base1 ] || rm -f ${OUT}_init.npz ${OUT}_init.json
  else
    until [ -f $INIT ] && [ -f $Q/full/v17b_mj_base_${T}_s${SEED}_r1_trace.npz ]; do sleep 10; done
    RF=""; [ -z "$CR" ] || RF="--grasp_close_rate $CR --grasp_open_rate $OR"
    CMD="scripts/isaac/run.sh scripts/isaac/run_policy.py --export $EXP --num_envs 128 --seed $SEED --init_from $INIT \
--object $OBJ --trace ${OUT}_trace.npz --no_delay --latency 2 --frame_period 2 --nominal_colors --speed $SP $RF \
--name q40_$(basename $OUT)"
    if [ ! -f ${OUT}_trace.npz ]; then
      echo "CMD: $CMD" > ${OUT}.log
      CUDA_VISIBLE_DEVICES=$GPU timeout 3600 $CMD >> ${OUT}.log 2>&1 || echo "FAILED $POL $ENG $C $T r$R s$SEED"
    fi
  fi
  [ -f ${OUT}_trace.npz ] || echo "FAILED (no trace) $POL $ENG $C $T r$R s$SEED"
done
echo "$(date +%T) lane done gpu$GPU lane$LANE"
