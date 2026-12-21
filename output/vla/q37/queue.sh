#!/bin/bash
# Step 37: generality benchmark (registered protocol: output/vla/q37/protocol.md, hash in NOTES.md #step37).
# Two frozen policies (v17b 5400, V19c 6199) x four settings (base; o07 = opening x0.7; c13 = closing x1.3; slow = arm speed
# 0.5 instead of 0.75) x two engines x four objects x fresh layout seeds 9 and 10, under
#   full   = the policy reacts to its own sensors in each engine (2 runs)                        -> 256 runs
#   replay = balanced open-loop replay of both engines' base commands of the SAME policy (1 run) -> 256 runs
# Sources M / I = the full-feedback base run 1 of each engine for that policy (same seed and object). Isaac starts from the
# v17b MuJoCo base run-1 start file of the same seed/object for BOTH policies (identical layouts; V19c's own MuJoCo start
# file is kept and compared in the analysis). Settings otherwise as Step 36. Each run log starts with its command line.
# Make the list: bash output/vla/q37/queue.sh make      Lanes: bash output/vla/q37/queue.sh <gpu> <lane>
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
Q=output/vla/q37; J=$Q/jobs.txt
tag() { python3 -c "import sys; k, d = sys.argv[1].split(':'); print(k + 'x'.join(str(round(float(x) * 1000)) for x in d.split('x')))" "$1"; }
OBJS="cyl:0.046x0.070 cyl:0.046x0.058 cyl:0.054x0.058 box:0.046x0.046x0.070"
CONDS="base o07 c13 slow"; SEEDS="9 10"; POLS="v17b v19c"
if [ "$1" = make ]; then
  mkdir -p $Q/full $Q/replay $Q/src; : > $J
  for p in $POLS; do for sd in $SEEDS; do for o in $OBJS; do echo "full $p mj base $o 1 $sd -" >> $J; done; done; done
  for p in $POLS; do for sd in $SEEDS; do for o in $OBJS; do echo "full $p is base $o 1 $sd -" >> $J; done; done; done
  for sd in $SEEDS; do for r in 1 2; do for p in $POLS; do for c in $CONDS; do for o in $OBJS; do for e in mj is; do
    [ "$c$r" = base1 ] || echo "full $p $e $c $o $r $sd -" >> $J; done; done; done; done; done; done
  for sd in $SEEDS; do for p in $POLS; do for src in M I; do for c in $CONDS; do for o in $OBJS; do for e in mj is; do
    echo "replay $p $e $c $o 1 $sd $src" >> $J; done; done; done; done; done; done
  wc -l $J; exit 0
fi
GPU=$1; LANE=$2
next_job() { flock $Q/jobs.lock bash -c "l=\$(head -1 $J); [ -n \"\$l\" ] && sed -i 1d $J; echo \$l"; }
while true; do
  L=$(next_job); [ -z "$L" ] && break
  set -- $L; MODE=$1; POL=$2; ENG=$3; C=$4; OBJ=$5; R=$6; SEED=$7; SRC=$8
  echo "$(date +%T) gpu$GPU lane$LANE $MODE $POL $ENG $C $OBJ r$R s$SEED $SRC"
  T=$(tag $OBJ)
  case $T in cyl46x70|cyl46x58|cyl54x58|box46x46x70) ;; *) echo "bad tag $T"; exit 1;; esac
  case $POL in
    v17b) RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real; CK=model_5400.pt; EXP=output/deploy/v17b5400;;
    v19c) RUN=logs/rsl_rl/g1_pick_place/2026-12-16_18-44-33_v19c_topple35; CK=model_6199.pt; EXP=output/deploy/v19c6199;;
    *) echo "bad policy $POL"; exit 1;;
  esac
  SP=0.75; CR=""; OR=""
  case $C in base) ;; c13) CR=1.3; OR=1.0;; o07) CR=1.0; OR=0.7;; slow) SP=0.5;; *) echo "bad cond $C"; exit 1;; esac
  INIT=$Q/full/v17b_mj_base_${T}_s${SEED}_r1_init.npz
  RP=""
  if [ $MODE = full ]; then
    OUT=$Q/full/${POL}_${ENG}_${C}_${T}_s${SEED}_r$R
  else
    case $SRC in M) SE=mj;; I) SE=is;; *) echo "bad source $SRC"; exit 1;; esac
    STR=$Q/full/${POL}_${SE}_base_${T}_s${SEED}_r1_trace.npz
    until [ -f $STR ]; do sleep 20; done
    RP=$Q/src/${POL}_${SRC}_${T}_s${SEED}.npz
    flock $Q/src.lock bash -c "[ -f $RP ] || .venv/bin/python -B scripts/vla/q24/make_replay_q35b.py $STR $RP" > /dev/null 2>&1
    OUT=$Q/replay/${POL}_${ENG}_${SRC}${C}_${T}_s${SEED}_r$R
  fi
  RA=""; [ -z "$RP" ] || RA="--replay $RP"
  if [ $ENG = mj ]; then
    RF=""; [ -z "$CR" ] || RF="--close_rate $CR --open_rate $OR"
    CMD="uv run python scripts/vla/q24/mj_grasp_q31b.py --run $RUN --checkpoint $CK --object $OBJ --num_envs 128 --seed $SEED \
--speed $SP $RF $RA --no_finger_offset --plain_hold --obj_inertia --out $OUT"
    if [ ! -f ${OUT}_trace.npz ]; then
      echo "CMD: $CMD" > ${OUT}.log
      CUDA_VISIBLE_DEVICES=$GPU timeout 1800 $CMD >> ${OUT}.log 2>&1 || echo "FAILED $MODE $POL $ENG $C $T r$R s$SEED $SRC"
    fi
    [ "$MODE$C$R" = fullbase1 ] || rm -f ${OUT}_init.npz ${OUT}_init.json
  else
    until [ -f $INIT ] && [ -f $Q/full/v17b_mj_base_${T}_s${SEED}_r1_trace.npz ]; do sleep 10; done
    RF=""; [ -z "$CR" ] || RF="--grasp_close_rate $CR --grasp_open_rate $OR"
    CMD="scripts/isaac/run.sh scripts/isaac/run_policy.py --export $EXP --num_envs 128 --seed $SEED --init_from $INIT \
--object $OBJ --trace ${OUT}_trace.npz --no_delay --latency 2 --frame_period 2 --nominal_colors --speed $SP $RF $RA \
--name q37_${MODE}_$(basename $OUT)"
    if [ ! -f ${OUT}_trace.npz ]; then
      echo "CMD: $CMD" > ${OUT}.log
      CUDA_VISIBLE_DEVICES=$GPU timeout 3600 $CMD >> ${OUT}.log 2>&1 || echo "FAILED $MODE $POL $ENG $C $T r$R s$SEED $SRC"
    fi
  fi
  [ -f ${OUT}_trace.npz ] || echo "FAILED (no trace) $MODE $POL $ENG $C $T r$R s$SEED $SRC"
done
echo "$(date +%T) lane done gpu$GPU lane$LANE"
