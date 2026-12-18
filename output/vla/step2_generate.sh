#!/bin/bash
# VLA Step 2: bulk demonstrations (v17b expert, Isaac). Seeds 1000..1053; odd seeds with expert sensor noise; light varied.
cd ~/Mohammad/pick_place
export CUDA_VISIBLE_DEVICES=1
OUT=~/Mohammad/vla/raw/v1
mkdir -p $OUT output/vla/gen_logs
for s in $(seq 1000 1053); do
  [ -f output/vla/gen_logs/done_$s ] && continue
  L=$(python3 -c "import random; random.seed($s); print(round(random.uniform(300,1000)))")
  NZ=""; [ $((s % 2)) -eq 1 ] && NZ="--noise"
  timeout 1800 scripts/isaac/run.sh scripts/vla/isaac_vla_scene.py --export output/deploy/v17b5400 --num_envs 64 --seed $s $NZ --light $L --record $OUT --name gen_s$s > output/vla/gen_logs/s$s.log 2>&1
  rc=$?
  n=$(grep -o "recorded [0-9]*" output/vla/gen_logs/s$s.log | awk "{print \$2}")
  echo "$(date +%H:%M) seed $s light $L noise=${NZ:+1} rc $rc recorded ${n:-0} total $(ls $OUT/*.json 2>/dev/null | wc -l)" >> output/vla/gen_logs/progress.txt
  [ $rc -eq 0 ] && touch output/vla/gen_logs/done_$s
  rm -f output/vla/gen_s$s.json
done
echo ALL_DONE >> output/vla/gen_logs/progress.txt
