#!/bin/bash
# Step 11: v6 = v5 trained 6000 more steps on the same rebalanced dataset v5 (the v5 loss was still falling; same
# recipe: --tune-visual, lr 3e-5, batch 32 on 2 GPUs) -> big fresh-seed test of v6 (same protocol as v3/v4/v5/expert).
LOG=~/Mohammad/vla/step11.log; V=~/Mohammad/vla; PP=~/Mohammad/pick_place
source $V/env.sh
export CUDA_VISIBLE_DEVICES=0,1
# quota: the final save writes 6.9 GB twice -> delete the checkpoint shards once its index appears (identical copy)
( until ls $V/runs/v6/checkpoint-*/model.safetensors.index.json >/dev/null 2>&1; do sleep 0.2; done; sleep 0.3
  rm -f $V/runs/v6/checkpoint-*/model-*.safetensors; echo "$(date +%T) save watcher: removed checkpoint shards" >> $LOG ) &
WPID=$!
echo "$(date +%T) train v6" > $LOG
uv run --no-sync torchrun --nproc_per_node=2 --master_port=29522 $V/tools/launch_finetune_testonly.py \
  --base-model-path $V/runs/v5/checkpoint-4000 --dataset-path $V/datasets/g1_pickplace_v5 --embodiment-tag REAL_G1 \
  --modality-config-path $V/tools/real_g1_config.py --num-gpus 2 \
  --output-dir $V/runs/v6 --max-steps 6000 --save-steps 100000 --save-total-limit 1 --save-only-model \
  --learning-rate 3e-5 --global-batch-size 32 --dataloader-num-workers 8 --no-use-wandb --tune-visual \
  --color-jitter-params brightness 0.3 contrast 0.3 saturation 0.15 hue 0.0 > $V/step11_v6_train.log 2>&1
RC=$?; echo "$(date +%T) TRAIN_EXIT $RC" >> $LOG; kill $WPID 2>/dev/null
[ $RC -eq 0 ] && [ -f $V/runs/v6/model.safetensors.index.json ] || { echo NO_V6_MODEL >> $LOG; exit 1; }
cd $PP
R=output/vla/runs_big_v6
for s in 8000 8001 8002; do echo "big_v6_clean_s$s|--seed $s --exec_h 8 --hand_rate_limit"; done > $R.txt
for s in 8000 8001 8002; do echo "big_v6_noise_s$s|--seed $s --exec_h 8 --hand_rate_limit --noise --vla_img_noise"; done >> $R.txt
for s in 8500 8501; do echo "big_v6_pair_s$s|--seed $s --pair --exec_h 8 --hand_rate_limit"; done >> $R.txt
head -4 $R.txt > ${R}_a.txt; tail -4 $R.txt > ${R}_b.txt
output/vla/vla_runs.sh 1 5591 $V/runs/v6 ${R}_a.txt >> $LOG 2>&1 &
output/vla/vla_runs.sh 0 5592 $V/runs/v6 ${R}_b.txt >> $LOG 2>&1 &
wait
echo "$(date +%T) CHAIN_V8_DONE" >> $LOG
