#!/bin/bash
# Step 34E2: confirmation of Step 34E on new layouts (seed 3), same conditions; frozen policies, no training.
# Copy of e_queue.sh with SEED=3, output dir e3 and no v15 jobs (v15 was rechecked after the last Isaac change).
# Conditions (policy, arm speed, grip closing-rate scale):
#   base = v17b 0.75 1.0 | v19c = V19c 0.75 1.0 | slow = v17b 0.5 1.0 | gr07 = v17b 0.75 0.7 | gr13 = v17b 0.75 1.3
# 4 objects x 5 conditions x 3 runs x 2 engines. MuJoCo uses the Step 34B matched flags (b5). Isaac starts from the MuJoCo
# base run-1 start file of the same object (layouts are identical across conditions; checked in the analysis).
# Last two jobs: frozen v15 default-path check of run_policy.py after the Step 34 opt-in flags.
# Make the list: bash output/vla/q34/e3_queue.sh make      Lanes: bash output/vla/q34/e3_queue.sh <gpu> <lane>
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
Q=output/vla/q34; S=$Q/e3; J=$Q/e3_jobs.txt; SEED=3
tag() { python3 -c "import sys; k, d = sys.argv[1].split(':'); print(k + 'x'.join(str(round(float(x) * 1000)) for x in d.split('x')))" "$1"; }
OBJS="cyl:0.046x0.070 cyl:0.046x0.058 cyl:0.054x0.058 box:0.046x0.046x0.070"
CONDS="base v19c slow gr07 gr13"
if [ "$1" = make ]; then
  mkdir -p $S; : > $J
  for o in $OBJS; do echo "mj base $o 1" >> $J; done              # start files first
  for r in 1 2 3; do for c in $CONDS; do for o in $OBJS; do
    [ "$c$r" = base1 ] || echo "mj $c $o $r" >> $J; done; done; done
  for r in 1 2 3; do for c in $CONDS; do for o in $OBJS; do echo "is $c $o $r" >> $J; done; done; done
  wc -l $J; exit 0
fi
GPU=$1; LANE=$2
next_job() { flock $Q/e3_jobs.lock bash -c "l=\$(head -1 $J); [ -n \"\$l\" ] && sed -i 1d $J; echo \$l"; }
while true; do
  L=$(next_job); [ -z "$L" ] && break
  set -- $L; ENG=$1; C=$2; OBJ=$3; R=$4
  echo "$(date +%T) gpu$GPU lane$LANE $ENG $C $OBJ r$R"
  if [ $ENG = v15 ]; then
    n=q34e_repro_v15_s$R
    [ -f output/isaac/$n.json ] || CUDA_VISIBLE_DEVICES=$GPU timeout 1800 scripts/isaac/run.sh scripts/isaac/run_policy.py \
      --export logs/rsl_rl/g1_pick_place/2026-12-11_14-03-05_v15_bodysafe/export --num_envs 64 --push_level 4 --self_collision \
      --seed $R --appearance_from logs/rsl_rl/g1_pick_place/2026-12-05_08-58-09_v11b/export/deploy_spec.json --name $n \
      > $Q/$n.log 2>&1 || echo "FAILED v15 s$R"
    continue
  fi
  T=$(tag $OBJ)
  case $T in cyl46x70|cyl46x58|cyl54x58|box46x46x70) ;; *) echo "bad tag $T"; exit 1;; esac
  POL=v17b; SP=0.75; GR=1.0
  case $C in
    base) ;; v19c) POL=v19c;; slow) SP=0.5;; gr07) GR=0.7;; gr13) GR=1.3;;
    *) echo "bad cond $C"; exit 1;;
  esac
  case $POL in
    v17b) RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real; CK=model_5400.pt; EXP=output/deploy/v17b5400;;
    v19c) RUN=logs/rsl_rl/g1_pick_place/2026-12-16_18-44-33_v19c_topple35; CK=model_6199.pt; EXP=output/deploy/v19c6199;;
  esac
  OUT=$S/${ENG}_${C}_${T}_s${SEED}_r$R
  INIT=$S/mj_base_${T}_s${SEED}_r1_init.npz
  if [ $ENG = mj ]; then
    [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU timeout 1800 uv run python scripts/vla/q24/mj_grasp_q31b.py \
      --run $RUN --checkpoint $CK --object $OBJ --num_envs 128 --seed $SEED --speed $SP --grasp_rate $GR \
      --no_finger_offset --plain_hold --obj_inertia --out $OUT > ${OUT}.log 2>&1 || echo "FAILED $ENG $C $T r$R"
    [ "$R" = 1 ] || rm -f ${OUT}_init.npz ${OUT}_init.json
  else
    until [ -f $INIT ] && [ -f $S/mj_base_${T}_s${SEED}_r1_trace.npz ]; do sleep 10; done
    GF=""; [ $GR = 1.0 ] || GF="--grasp_rate $GR"
    [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU timeout 3600 scripts/isaac/run.sh scripts/isaac/run_policy.py \
      --export $EXP --num_envs 128 --seed $SEED --init_from $INIT --object $OBJ --trace ${OUT}_trace.npz --no_delay --latency 2 \
      --frame_period 2 --nominal_colors --speed $SP $GF --name q34e3_$(basename $OUT) > ${OUT}.log 2>&1 \
      || echo "FAILED $ENG $C $T r$R"
  fi
done
echo "$(date +%T) lane done gpu$GPU lane$LANE"
