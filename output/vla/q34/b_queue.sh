#!/bin/bash
# Step 34B: MuJoCo same-start repeats with the Isaac-matching opt-in fixes (frozen v17b 5400, no training).
#   b5   = --no_finger_offset --plain_hold --obj_inertia                (all three MuJoCo-only differences removed)
#   foff = --plain_hold --obj_inertia --foff_seed <r>                    (finger offset re-drawn per repeat)
# Shared job list under flock. Make the list:  bash output/vla/q34/b_queue.sh make
# Lanes:                                      bash output/vla/q34/b_queue.sh <gpu> <lane>
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
Q=output/vla/q34; S=$Q/b; J=$Q/b_jobs.txt
RUN=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real; CK=model_5400.pt
tag() { python3 -c "import sys; k, d = sys.argv[1].split(':'); print(k + 'x'.join(str(round(float(x) * 1000)) for x in d.split('x')))" "$1"; }
if [ "$1" = make ]; then
  mkdir -p $S; : > $J
  for r in 1 2 3 4 5 6 7 8 9 10; do
    for o in cyl:0.046x0.070 cyl:0.046x0.058 cyl:0.054x0.058 box:0.046x0.046x0.070; do echo "b5 $o $r" >> $J; done
    for o in cyl:0.046x0.070 cyl:0.046x0.058; do echo "foff $o $r" >> $J; done
  done
  wc -l $J; exit 0
fi
GPU=$1; LANE=$2
next_job() { flock $Q/b_jobs.lock bash -c "l=\$(head -1 $J); [ -n \"\$l\" ] && sed -i 1d $J; echo \$l"; }
while true; do
  L=$(next_job); [ -z "$L" ] && break
  set -- $L; C=$1; OBJ=$2; R=$3
  T=$(tag $OBJ)
  case $T in cyl46x70|cyl46x58|cyl54x58|box46x46x70) ;; *) echo "bad tag $T"; exit 1;; esac
  case $C in
    b5) F="--no_finger_offset --plain_hold --obj_inertia";;
    foff) F="--plain_hold --obj_inertia --foff_seed $R";;
    *) echo "bad cond $C"; exit 1;;
  esac
  OUT=$S/mj_${C}_v17b_${T}_s1_r$R
  echo "$(date +%T) gpu$GPU lane$LANE $C $T r$R"
  [ -f ${OUT}_trace.npz ] || CUDA_VISIBLE_DEVICES=$GPU timeout 1800 uv run python scripts/vla/q24/mj_grasp_q31b.py \
      --run $RUN --checkpoint $CK --object $OBJ --num_envs 128 --seed 1 $F --out $OUT > ${OUT}.log 2>&1 \
    || echo "FAILED $C $T r$R"
  [ "$R" = 1 ] || rm -f ${OUT}_init.npz ${OUT}_init.json  # r1 keeps its start file (checked against 31B.2)
done
echo "$(date +%T) lane done gpu$GPU lane$LANE"
