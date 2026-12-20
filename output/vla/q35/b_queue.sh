#!/bin/bash
# Step 35B: open-loop replay of the 35A base run-1 actions (sources M = MuJoCo, I = Isaac) with closing rate 0.7/1.0/1.3
# in both engines (registered protocol: NOTES.md #step35b). Frozen v17b 5400 (only for the env config; actions replayed).
# 2 sources x 3 rates x 4 objects x 2 engines x 2 runs = 96 runs.
# Make replay files + list: bash output/vla/q35/b_queue.sh make      Lanes: bash output/vla/q35/b_queue.sh <gpu> <lane>
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
Q=output/vla/q35; A=$Q/a; S=$Q/b; J=$Q/b_jobs.txt; SEED=4
tag() { python3 -c "import sys; k, d = sys.argv[1].split(':'); print(k + 'x'.join(str(round(float(x) * 1000)) for x in d.split('x')))" "$1"; }
OBJS="cyl:0.046x0.070 cyl:0.046x0.058 cyl:0.054x0.058 box:0.046x0.046x0.070"
CONDS="c07 base c13"
if [ "$1" = make ]; then
  mkdir -p $S/replay; : > $J
  for o in $OBJS; do T=$(tag $o)
    .venv/bin/python -B scripts/vla/q24/make_replay_q35b.py $A/mj_base_${T}_s${SEED}_r1_trace.npz $S/replay/M_${T}.npz
    .venv/bin/python -B scripts/vla/q24/make_replay_q35b.py $A/is_base_${T}_s${SEED}_r1_trace.npz $S/replay/I_${T}.npz
  done
  for r in 1 2; do for src in M I; do for c in $CONDS; do for o in $OBJS; do echo "mj $src $c $o $r" >> $J; done; done; done; done
  for r in 1 2; do for src in M I; do for c in $CONDS; do for o in $OBJS; do echo "is $src $c $o $r" >> $J; done; done; done; done
  wc -l $J; exit 0
fi
GPU=$1; LANE=$2
next_job() { flock $Q/b_jobs.lock bash -c "l=\$(head -1 $J); [ -n \"\$l\" ] && sed -i 1d $J; echo \$l"; }
RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real; CK=model_5400.pt; EXP=output/deploy/v17b5400
while true; do
  L=$(next_job); [ -z "$L" ] && break
  set -- $L; ENG=$1; SRC=$2; C=$3; OBJ=$4; R=$5
  echo "$(date +%T) gpu$GPU lane$LANE $ENG $SRC $C $OBJ r$R"
  T=$(tag $OBJ)
  case $T in cyl46x70|cyl46x58|cyl54x58|box46x46x70) ;; *) echo "bad tag $T"; exit 1;; esac
  case $C in base) CR="";; c07) CR=0.7;; c13) CR=1.3;; *) echo "bad cond $C"; exit 1;; esac
  RP=$S/replay/${SRC}_${T}.npz
  OUT=$S/${ENG}_${SRC}${C}_${T}_s${SEED}_r$R
  INIT=$A/mj_base_${T}_s${SEED}_r1_init.npz
  if [ $ENG = mj ]; then
    RF=""; [ -z "$CR" ] || RF="--close_rate $CR --open_rate 1.0"
    [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU timeout 1800 uv run python scripts/vla/q24/mj_grasp_q31b.py \
      --run $RUN --checkpoint $CK --object $OBJ --num_envs 128 --seed $SEED --speed 0.75 $RF --replay $RP \
      --no_finger_offset --plain_hold --obj_inertia --out $OUT > ${OUT}.log 2>&1 || echo "FAILED $ENG $SRC $C $T r$R"
    rm -f ${OUT}_init.npz ${OUT}_init.json
  else
    RF=""; [ -z "$CR" ] || RF="--grasp_close_rate $CR --grasp_open_rate 1.0"
    [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU timeout 3600 scripts/isaac/run.sh scripts/isaac/run_policy.py \
      --export $EXP --num_envs 128 --seed $SEED --init_from $INIT --object $OBJ --trace ${OUT}_trace.npz --no_delay --latency 2 \
      --frame_period 2 --nominal_colors --speed 0.75 $RF --replay $RP --name q35b_$(basename $OUT) > ${OUT}.log 2>&1 \
      || echo "FAILED $ENG $SRC $C $T r$R"
  fi
  [ -f ${OUT}_trace.npz ] || echo "FAILED (no trace) $ENG $SRC $C $T r$R"
done
echo "$(date +%T) lane done gpu$GPU lane$LANE"
