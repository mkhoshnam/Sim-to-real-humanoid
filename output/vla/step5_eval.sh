#!/bin/bash
# VLA Step 5: closed-loop Isaac test of a fine-tuned checkpoint vs the v17b expert on the same held-out seeds.
# usage: step5_eval.sh <checkpoint_dir> <tag> [exec_h]
CK=$1; TAG=$2; EH=${3:-8}
cd ~/Mohammad/pick_place
export CUDA_VISIBLE_DEVICES=1
tmux kill-session -t =pp_vla_bridge 2>/dev/null
tmux new-session -d -s pp_vla_bridge "source ~/Mohammad/vla/env.sh && uv run --no-sync python ~/Mohammad/pick_place/scripts/vla/gr00t_bridge_server.py --model-path $CK --port 5591 > ~/Mohammad/vla/bridge_$TAG.log 2>&1"
for i in $(seq 1 120); do grep -q READY ~/Mohammad/vla/bridge_$TAG.log 2>/dev/null && break; sleep 5; done
for cfg in "5000 clean" "5001 noise"; do
  set -- $cfg; S=$1; NZ=""; [ $2 = noise ] && NZ="--noise"
  scripts/isaac/run.sh scripts/vla/isaac_vla_scene.py --export output/deploy/v17b5400 --num_envs 64 --seed $S $NZ --vla 5591 --exec_h $EH --video 4 --name vla_${TAG}_$2_s$S > output/vla/step5_${TAG}_$2.log 2>&1
  [ -f output/vla/expert_$2_s$S.json ] || scripts/isaac/run.sh scripts/vla/isaac_vla_scene.py --export output/deploy/v17b5400 --num_envs 64 --seed $S $NZ --name expert_$2_s$S > output/vla/step5_expert_$2.log 2>&1
done
tmux kill-session -t =pp_vla_bridge
echo STEP5_DONE
