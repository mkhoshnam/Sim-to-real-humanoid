#!/bin/bash
# VLA Step 8: DAgger data. The VLA (<ckpt>) drives until a random 1-6 s, then the v17b expert takes over; the recorded
# commands are the expert's at every step (labels on VLA-visited states). Only episodes the expert finishes are kept.
# usage: step8_dagger.sh <gpu> <port> <ckpt> <first_seed> <last_seed>   (odd seeds: expert sensor noise; light varied)
GPU=$1; PORT=$2; CK=$3; S0=$4; S1=$5
cd ~/Mohammad/pick_place
export CUDA_VISIBLE_DEVICES=$GPU
OUT=~/Mohammad/vla/raw/dagger1; LG=output/vla/dagger_logs
mkdir -p $OUT $LG
BS=pp_vla_bridge$PORT; BL=~/Mohammad/vla/bridge_$PORT.log
tmux kill-session -t =$BS 2>/dev/null; rm -f $BL
tmux new-session -d -s $BS "source ~/Mohammad/vla/env.sh && export CUDA_VISIBLE_DEVICES=$GPU && uv run --no-sync python ~/Mohammad/pick_place/scripts/vla/gr00t_bridge_server.py --model-path $CK --port $PORT > $BL 2>&1"
for i in $(seq 1 120); do grep -q READY $BL 2>/dev/null && break; sleep 5; done
for s in $(seq $S0 $S1); do
  [ -f $LG/done_$s ] && continue
  L=$(python3 -c "import random; random.seed($s); print(round(random.uniform(300,1000)))")
  NZ=""; [ $((s % 2)) -eq 1 ] && NZ="--noise"
  timeout 2400 scripts/isaac/run.sh scripts/vla/isaac_vla_scene.py --export output/deploy/v17b5400 --num_envs 64 --seed $s $NZ --light $L --vla $PORT --exec_h 8 --dagger_switch 1 6 --record $OUT --record_tail_s -1 --name dag_s$s > $LG/s$s.log 2>&1
  rc=$?
  n=$(grep -o "recorded [0-9]*" $LG/s$s.log | awk "{print \$2}")
  echo "$(date +%H:%M) gpu $GPU seed $s light $L noise=${NZ:+1} rc $rc recorded ${n:-0} total $(ls $OUT/*.json 2>/dev/null | wc -l)" >> $LG/progress.txt
  [ $rc -eq 0 ] && touch $LG/done_$s
done
tmux kill-session -t =$BS
echo "DAGGER_DONE gpu $GPU" >> $LG/progress.txt
