#!/bin/bash
# Step 35A2: held-out decision test (registered protocol: NOTES.md #step35a2). Copy of a_queue.sh with seeds 5 and 6 and
# three conditions: base 1.0 1.0 | o07 1.0 0.7 (MuJoCo's pick in 35A) | c13 1.3 1.0 (Isaac's pick in 35A).
# 4 objects x 3 conditions x 3 runs x 2 engines x 2 seeds = 144 runs. MuJoCo uses the Step 34B matched flags (b5) and the opt-in
# mj_grasp_q31b.py --close_rate/--open_rate; Isaac run_policy.py --grasp_close_rate/--grasp_open_rate and starts from the
# MuJoCo base run-1 start file of the same object.
# Make the list: bash output/vla/q35/a_queue.sh make      Lanes: bash output/vla/q35/a_queue.sh <gpu> <lane>
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
Q=output/vla/q35; S=$Q/a2; J=$Q/a2_jobs.txt
tag() { python3 -c "import sys; k, d = sys.argv[1].split(':'); print(k + 'x'.join(str(round(float(x) * 1000)) for x in d.split('x')))" "$1"; }
OBJS="cyl:0.046x0.070 cyl:0.046x0.058 cyl:0.054x0.058 box:0.046x0.046x0.070"
CONDS="base o07 c13"; SEEDS="5 6"
if [ "$1" = make ]; then
  mkdir -p $S; : > $J
  for sd in $SEEDS; do for o in $OBJS; do echo "mj base $o 1 $sd" >> $J; done; done     # start files first
  for sd in $SEEDS; do for r in 1 2 3; do for c in $CONDS; do for o in $OBJS; do
    [ "$c$r" = base1 ] || echo "mj $c $o $r $sd" >> $J; done; done; done; done
  for sd in $SEEDS; do for r in 1 2 3; do for c in $CONDS; do for o in $OBJS; do echo "is $c $o $r $sd" >> $J; done; done; done; done
  wc -l $J; exit 0
fi
GPU=$1; LANE=$2
next_job() { flock $Q/a2_jobs.lock bash -c "l=\$(head -1 $J); [ -n \"\$l\" ] && sed -i 1d $J; echo \$l"; }
RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real; CK=model_5400.pt; EXP=output/deploy/v17b5400
while true; do
  L=$(next_job); [ -z "$L" ] && break
  set -- $L; ENG=$1; C=$2; OBJ=$3; R=$4; SEED=$5
  echo "$(date +%T) gpu$GPU lane$LANE $ENG $C $OBJ r$R s$SEED"
  T=$(tag $OBJ)
  case $T in cyl46x70|cyl46x58|cyl54x58|box46x46x70) ;; *) echo "bad tag $T"; exit 1;; esac
  case $C in
    base) CR=""; OR="";; c13) CR=1.3; OR=1.0;; o07) CR=1.0; OR=0.7;;
    *) echo "bad cond $C"; exit 1;;
  esac
  OUT=$S/${ENG}_${C}_${T}_s${SEED}_r$R
  INIT=$S/mj_base_${T}_s${SEED}_r1_init.npz
  if [ $ENG = mj ]; then
    RF=""; [ -z "$CR" ] || RF="--close_rate $CR --open_rate $OR"
    [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU timeout 1800 uv run python scripts/vla/q24/mj_grasp_q31b.py \
      --run $RUN --checkpoint $CK --object $OBJ --num_envs 128 --seed $SEED --speed 0.75 $RF \
      --no_finger_offset --plain_hold --obj_inertia --out $OUT > ${OUT}.log 2>&1 || echo "FAILED $ENG $C $T r$R"
    [ "$R" = 1 ] || rm -f ${OUT}_init.npz ${OUT}_init.json
  else
    until [ -f $INIT ] && [ -f $S/mj_base_${T}_s${SEED}_r1_trace.npz ]; do sleep 10; done
    RF=""; [ -z "$CR" ] || RF="--grasp_close_rate $CR --grasp_open_rate $OR"
    [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU timeout 3600 scripts/isaac/run.sh scripts/isaac/run_policy.py \
      --export $EXP --num_envs 128 --seed $SEED --init_from $INIT --object $OBJ --trace ${OUT}_trace.npz --no_delay --latency 2 \
      --frame_period 2 --nominal_colors --speed 0.75 $RF --name q35a2_$(basename $OUT) > ${OUT}.log 2>&1 \
      || echo "FAILED $ENG $C $T r$R"
    [ -f ${OUT}_trace.npz ] || echo "FAILED (no trace) $ENG $C $T r$R"
  fi
done
echo "$(date +%T) lane done gpu$GPU lane$LANE"
