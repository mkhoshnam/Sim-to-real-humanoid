#!/bin/bash
# Generic VLA eval batch on one GPU: start a bridge for <ckpt> on <gpu>:<port>, run each "name|extra args" line of
# <runs_file> as isaac_vla_scene.py --vla <port> ... --name <name>, then stop the bridge.
# usage: [NENV=64] vla_runs.sh <gpu> <port> <ckpt> <runs_file>; a line "name|args" with ckpt "expert" runs the expert (no bridge)
GPU=$1; PORT=$2; CK=$3; RF=$4
cd ~/Mohammad/pick_place
export CUDA_VISIBLE_DEVICES=$GPU
BS=pp_vla_bridge$PORT; BL=~/Mohammad/vla/bridge_$PORT.log
if [ "$CK" = expert ]; then
  VLA_ARG=""
else
  VLA_ARG="--vla $PORT"
  tmux kill-session -t =$BS 2>/dev/null; rm -f $BL
  tmux new-session -d -s $BS "source ~/Mohammad/vla/env.sh && export CUDA_VISIBLE_DEVICES=$GPU && uv run --no-sync python ~/Mohammad/pick_place/scripts/vla/gr00t_bridge_server.py --model-path $CK --port $PORT > $BL 2>&1"
  for i in $(seq 1 120); do grep -q READY $BL 2>/dev/null && break; sleep 5; done
fi
while IFS='|' read -r NAME ARGS; do
  [ -z "$NAME" ] && continue
  rm -f output/vla/$NAME.json
  scripts/isaac/run.sh scripts/vla/isaac_vla_scene.py --export output/deploy/v17b5400 --num_envs ${NENV:-64} $VLA_ARG $ARGS --name $NAME > output/vla/run_$NAME.log 2>&1
  RC=$?
  if [ $RC -eq 0 ] && [ -f output/vla/$NAME.json ]; then echo "$(date +%T) done $NAME"; else echo "$(date +%T) FAILED $NAME (rc $RC)"; fi
done < $RF
[ -n "$VLA_ARG" ] && tmux kill-session -t =$BS
echo RUNS_DONE
