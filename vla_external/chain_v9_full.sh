#!/bin/bash
# Step 12/13 (2026-12-14):
#  (a) delay benchmark on v5, clean seeds 8000-8002, measured delay 0.32 s + U[0, 0.08] s jitter:
#      async (robot keeps executing the old chunk) / async + 4-step blend / async + GR00T built-in RTC (8 extra, ramp 3)
#      (synchronous reference = big_v5_clean_s800x)
#  (b) v7 = v5 checkpoint-4000 + 6000 steps (same budget as v6 = the "more steps, uniform data" control) with
#      the history fix (allow_padding: early windows no longer see the episode's LAST frame as their t-20 frame),
#      phase-balanced sampling 25/30/25/10/10 (meta/phase_weights.json) and dataset seed 7
#  (c) big test of v7 + new-protocol noise runs of v5 and the expert (eval fixes changed the noise runs)
LOG=~/Mohammad/vla/step12.log; V=~/Mohammad/vla; PP=~/Mohammad/pick_place
cd $PP
echo "$(date +%T) delay benchmark" > $LOG
R=output/vla/runs_delay
D="--exec_h 8 --hand_rate_limit --vla_delay_s 0.32 --vla_delay_jitter_s 0.08"
for s in 8000 8001 8002; do echo "dl_async_s$s|--seed $s $D"; done > ${R}_a.txt
for s in 8000 8001; do echo "dl_rtc_s$s|--seed $s $D --vla_rtc 8 3"; done >> ${R}_a.txt
for s in 8000 8001 8002; do echo "dl_blend_s$s|--seed $s $D --vla_blend 4"; done > ${R}_b.txt
echo "dl_rtc_s8002|--seed 8002 $D --vla_rtc 8 3" >> ${R}_b.txt
output/vla/vla_runs.sh 1 5591 $V/runs/v5 $PP/${R}_a.txt >> $LOG 2>&1 &
output/vla/vla_runs.sh 0 5592 $V/runs/v5 $PP/${R}_b.txt >> $LOG 2>&1 &
wait
echo "$(date +%T) DELAY_DONE" >> $LOG

# quota: about 7 GB free, a save needs 6.9 GB -> v6 (= v5 on the big test, 50.2 vs 51.6%, results kept) goes
rm -rf $V/runs/v6 && echo "$(date +%T) deleted runs/v6" >> $LOG
source $V/env.sh
export CUDA_VISIBLE_DEVICES=0,1
( until ls $V/runs/v7/checkpoint-*/model.safetensors.index.json >/dev/null 2>&1; do sleep 0.2; done; sleep 0.3
  rm -f $V/runs/v7/checkpoint-*/model-*.safetensors; echo "$(date +%T) save watcher: removed checkpoint shards" >> $LOG ) &
WPID=$!
echo "$(date +%T) train v7" >> $LOG
GR00T_ALLOW_PADDING=1 GR00T_DATA_SEED=7 GR00T_PHASE_WEIGHTS=$V/datasets/g1_pickplace_v5/meta/phase_weights.json \
uv run --no-sync torchrun --nproc_per_node=2 --master_port=29523 $V/tools/launch_finetune_testonly.py \
  --base-model-path $V/runs/v5/checkpoint-4000 --dataset-path $V/datasets/g1_pickplace_v5 --embodiment-tag REAL_G1 \
  --modality-config-path $V/tools/real_g1_config.py --num-gpus 2 \
  --output-dir $V/runs/v7 --max-steps 6000 --save-steps 100000 --save-total-limit 1 --save-only-model \
  --learning-rate 3e-5 --global-batch-size 32 --dataloader-num-workers 8 --no-use-wandb --tune-visual \
  --color-jitter-params brightness 0.3 contrast 0.3 saturation 0.15 hue 0.0 > $V/step13_v7_train.log 2>&1
RC=$?; echo "$(date +%T) TRAIN_EXIT $RC" >> $LOG; kill $WPID 2>/dev/null
[ $RC -eq 0 ] && [ -f $V/runs/v7/model.safetensors.index.json ] || { echo NO_V7_MODEL >> $LOG; exit 1; }

cd $PP
R=output/vla/runs_big_v7
for s in 8000 8001 8002; do echo "big_v7_clean_s$s|--seed $s --exec_h 8 --hand_rate_limit"; done > ${R}_a.txt
for s in 8500 8501; do echo "big_v7_pair_s$s|--seed $s --pair --exec_h 8 --hand_rate_limit"; done >> ${R}_a.txt
for s in 8000 8001 8002; do echo "big_v7_noise_s$s|--seed $s --exec_h 8 --hand_rate_limit --noise --vla_img_noise"; done > ${R}_b.txt
for s in 8000 8001 8002; do echo "big2_v5_noise_s$s|--seed $s --exec_h 8 --hand_rate_limit --noise --vla_img_noise"; done > output/vla/runs_big2_v5.txt
for s in 8000 8001 8002; do echo "big2_expert_noise_s$s|--seed $s --exec_h 8 --hand_rate_limit --noise"; done > output/vla/runs_big2_expert.txt
( output/vla/vla_runs.sh 1 5591 $V/runs/v7 $PP/${R}_a.txt; output/vla/vla_runs.sh 1 5591 expert $PP/output/vla/runs_big2_expert.txt ) >> $LOG 2>&1 &
( output/vla/vla_runs.sh 0 5592 $V/runs/v7 $PP/${R}_b.txt; output/vla/vla_runs.sh 0 5592 $V/runs/v5 $PP/output/vla/runs_big2_v5.txt ) >> $LOG 2>&1 &
wait
echo "$(date +%T) CHAIN_V9_DONE" >> $LOG
