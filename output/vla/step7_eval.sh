#!/bin/bash
# VLA Step 7 (review follow-up): does the VLA follow the words, and does it survive a realistic inference delay?
#   pair  : --pair scenes (same scene twice, only the instruction differs), VLA vs v17b expert, seed 6000
#   delay : seed 5000 clean with --vla_delay_s $DL (robot keeps executing the old chunk while the VLA thinks)
#   b1    : batch-1 query latency (1 env, 4 s)
#   recheck: expert seed 5000 clean again on GPU 1 -> should equal expert_clean_s5000.json (default path unchanged)
# usage: step7_eval.sh <checkpoint_dir> <tag> [delay_s]
CK=$1; TAG=$2; DL=${3:-0.4}
cd ~/Mohammad/pick_place
R=scripts/isaac/run.sh; S=scripts/vla/isaac_vla_scene.py; EX="--export output/deploy/v17b5400"
G0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
if [ "$G0" -lt 1000 ]; then  # expert-only runs on GPU 0 in parallel when it is free
  CUDA_VISIBLE_DEVICES=0 $R $S $EX --num_envs 64 --seed 6000 --pair --video 4 --name expert_pair_s6000 > output/vla/step7_expert_pair.log 2>&1 &
  EXP_PID=$!
fi
export CUDA_VISIBLE_DEVICES=1
tmux kill-session -t =pp_vla_bridge 2>/dev/null
rm -f ~/Mohammad/vla/bridge7_$TAG.log
tmux new-session -d -s pp_vla_bridge "source ~/Mohammad/vla/env.sh && uv run --no-sync python ~/Mohammad/pick_place/scripts/vla/gr00t_bridge_server.py --model-path $CK --port 5591 > ~/Mohammad/vla/bridge7_$TAG.log 2>&1"
for i in $(seq 1 120); do grep -q READY ~/Mohammad/vla/bridge7_$TAG.log 2>/dev/null && break; sleep 5; done
$R $S $EX --num_envs 64 --seed 6000 --pair --vla 5591 --exec_h 8 --video 4 --name vla_${TAG}_pair_s6000 > output/vla/step7_${TAG}_pair.log 2>&1
$R $S $EX --num_envs 64 --seed 5000 --vla 5591 --exec_h 8 --vla_delay_s $DL --video 4 --name vla_${TAG}_delay${DL}_clean_s5000 > output/vla/step7_${TAG}_delay.log 2>&1
$R $S $EX --num_envs 1 --seed 5000 --seconds 4 --vla 5591 --exec_h 8 --name vla_${TAG}_b1_latency > output/vla/step7_${TAG}_b1.log 2>&1
tmux kill-session -t =pp_vla_bridge
[ -z "$EXP_PID" ] && $R $S $EX --num_envs 64 --seed 6000 --pair --video 4 --name expert_pair_s6000 > output/vla/step7_expert_pair.log 2>&1
$R $S $EX --num_envs 64 --seed 5000 --name expert_clean_s5000_recheck > output/vla/step7_recheck.log 2>&1  # same GPU as the original
[ -n "$EXP_PID" ] && wait $EXP_PID
echo STEP7_DONE
