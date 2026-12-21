#!/bin/bash
# Step 36: the exact 35A2 decision (base / o07 / c13) under full feedback, balanced open-loop replay and shared-approach
# hand-over, on fresh layout seeds 7 and 8 (registered protocol: output/vla/q36/protocol.md, hash in NOTES.md #step36).
# full: 3 conds x 4 objects x 2 engines x 3 runs x 2 seeds = 144; replay: x 2 sources x 2 runs = 192; on: x 2 sources x 1 run = 96.
# Sources M / I = the full-feedback base run 1 of each engine (same seed and object). Settings as 35A2 / 35B / 35C.
# Make the list: bash output/vla/q36/queue.sh make      Lanes: bash output/vla/q36/queue.sh <gpu> <lane>
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
Q=output/vla/q36; J=$Q/jobs.txt
tag() { python3 -c "import sys; k, d = sys.argv[1].split(':'); print(k + 'x'.join(str(round(float(x) * 1000)) for x in d.split('x')))" "$1"; }
OBJS="cyl:0.046x0.070 cyl:0.046x0.058 cyl:0.054x0.058 box:0.046x0.046x0.070"
CONDS="base o07 c13"; SEEDS="7 8"
if [ "$1" = make ]; then
  mkdir -p $Q/full $Q/replay $Q/on $Q/src; : > $J
  for sd in $SEEDS; do for o in $OBJS; do echo "full mj base $o 1 $sd -" >> $J; done; done      # start files + source M
  for sd in $SEEDS; do for o in $OBJS; do echo "full is base $o 1 $sd -" >> $J; done; done      # source I
  for sd in $SEEDS; do for r in 1 2 3; do for c in $CONDS; do for o in $OBJS; do for e in mj is; do
    [ "$c$r" = base1 ] || echo "full $e $c $o $r $sd -" >> $J; done; done; done; done; done
  for sd in $SEEDS; do for r in 1 2; do for src in M I; do for c in $CONDS; do for o in $OBJS; do for e in mj is; do
    echo "replay $e $c $o $r $sd $src" >> $J; done; done; done; done; done; done
  for sd in $SEEDS; do for src in M I; do for c in $CONDS; do for o in $OBJS; do for e in mj is; do
    echo "on $e $c $o 1 $sd $src" >> $J; done; done; done; done; done
  wc -l $J; exit 0
fi
GPU=$1; LANE=$2
next_job() { flock $Q/jobs.lock bash -c "l=\$(head -1 $J); [ -n \"\$l\" ] && sed -i 1d $J; echo \$l"; }
RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real; CK=model_5400.pt; EXP=output/deploy/v17b5400
while true; do
  L=$(next_job); [ -z "$L" ] && break
  set -- $L; MODE=$1; ENG=$2; C=$3; OBJ=$4; R=$5; SEED=$6; SRC=$7
  echo "$(date +%T) gpu$GPU lane$LANE $MODE $ENG $C $OBJ r$R s$SEED $SRC"
  T=$(tag $OBJ)
  case $T in cyl46x70|cyl46x58|cyl54x58|box46x46x70) ;; *) echo "bad tag $T"; exit 1;; esac
  case $C in base) CR=""; OR="";; c13) CR=1.3; OR=1.0;; o07) CR=1.0; OR=0.7;; *) echo "bad cond $C"; exit 1;; esac
  INIT=$Q/full/mj_base_${T}_s${SEED}_r1_init.npz
  RP=""; XF=""
  if [ $MODE = full ]; then
    OUT=$Q/full/${ENG}_${C}_${T}_s${SEED}_r$R
  else
    case $SRC in M) SE=mj;; I) SE=is;; *) echo "bad source $SRC"; exit 1;; esac
    STR=$Q/full/${SE}_base_${T}_s${SEED}_r1_trace.npz
    until [ -f $STR ]; do sleep 20; done
    RB=$Q/src/${SRC}_${T}_s${SEED}.npz; RO=$Q/src/${SRC}_${T}_s${SEED}_on.npz
    flock $Q/src.lock bash -c "[ -f $RB ] || .venv/bin/python -B scripts/vla/q24/make_replay_q35b.py $STR $RB; \
      [ -f $RO ] || .venv/bin/python -B scripts/vla/q24/make_replay_q35c.py $RB $RO onset" > /dev/null 2>&1
    if [ $MODE = replay ]; then RP=$RB; else RP=$RO; XF="--replay_switch"; fi
    OUT=$Q/$MODE/${ENG}_${SRC}${C}_${T}_s${SEED}_r$R
  fi
  RA=""; [ -z "$RP" ] || RA="--replay $RP $XF"
  if [ $ENG = mj ]; then
    RF=""; [ -z "$CR" ] || RF="--close_rate $CR --open_rate $OR"
    [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU timeout 1800 uv run python scripts/vla/q24/mj_grasp_q31b.py \
      --run $RUN --checkpoint $CK --object $OBJ --num_envs 128 --seed $SEED --speed 0.75 $RF $RA \
      --no_finger_offset --plain_hold --obj_inertia --out $OUT > ${OUT}.log 2>&1 || echo "FAILED $MODE $ENG $C $T r$R s$SEED $SRC"
    [ "$MODE$C$R" = fullbase1 ] || rm -f ${OUT}_init.npz ${OUT}_init.json
  else
    until [ -f $INIT ] && [ -f $Q/full/mj_base_${T}_s${SEED}_r1_trace.npz ]; do sleep 10; done
    RF=""; [ -z "$CR" ] || RF="--grasp_close_rate $CR --grasp_open_rate $OR"
    [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU timeout 3600 scripts/isaac/run.sh scripts/isaac/run_policy.py \
      --export $EXP --num_envs 128 --seed $SEED --init_from $INIT --object $OBJ --trace ${OUT}_trace.npz --no_delay --latency 2 \
      --frame_period 2 --nominal_colors --speed 0.75 $RF $RA --name q36_${MODE}_$(basename $OUT) > ${OUT}.log 2>&1 \
      || echo "FAILED $MODE $ENG $C $T r$R s$SEED $SRC"
  fi
  [ -f ${OUT}_trace.npz ] || echo "FAILED (no trace) $MODE $ENG $C $T r$R s$SEED $SRC"
done
echo "$(date +%T) lane done gpu$GPU lane$LANE"
