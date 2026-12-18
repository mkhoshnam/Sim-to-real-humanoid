#!/bin/bash
# Step 9: v4 = v3 + vision encoder unfrozen (--tune-visual; peak 42.3 GB/GPU at 16/GPU, 2.36 s/it) on dataset v3,
# 4000 steps, lr 3e-5 -> dedupe -> eval (seeds 5000/5001 + pair 6000, exec_h 8, both GPUs).
LOG=~/Mohammad/vla/step9_v4.log
source ~/Mohammad/vla/env.sh
G0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
if [ "$G0" -lt 1000 ]; then export CUDA_VISIBLE_DEVICES=0,1; NG=2; else echo "GPU 0 busy ($G0 MiB): 1 GPU at batch 32 would not fit with tune-visual" > $LOG; exit 1; fi
echo "$(date +%T) train v4 on GPUs $CUDA_VISIBLE_DEVICES" > $LOG
uv run --no-sync torchrun --nproc_per_node=$NG --master_port=29520 ~/Mohammad/vla/tools/launch_finetune_testonly.py \
  --base-model-path ~/Mohammad/vla/runs/v3/checkpoint-4000 \
  --dataset-path ~/Mohammad/vla/datasets/g1_pickplace_v3 --embodiment-tag REAL_G1 \
  --modality-config-path ~/Mohammad/vla/tools/real_g1_config.py --num-gpus $NG \
  --output-dir ~/Mohammad/vla/runs/v4 --max-steps 4000 --save-steps 100000 --save-total-limit 1 --save-only-model \
  --learning-rate 3e-5 --global-batch-size 32 --dataloader-num-workers 8 --no-use-wandb --tune-visual \
  --color-jitter-params brightness 0.3 contrast 0.3 saturation 0.15 hue 0.0 > ~/Mohammad/vla/step9_v4_train.log 2>&1
RC=$?; echo "$(date +%T) TRAIN_EXIT $RC" >> $LOG
cd ~/Mohammad/vla/runs/v4 || exit 1
CK=$(ls -d checkpoint-* 2>/dev/null | head -1)
if [ -f model.safetensors.index.json ]; then
  for f in model-*.safetensors; do [ -f $CK/$f ] && cmp -s $f $CK/$f && ln -f $CK/$f $f; done
  M=~/Mohammad/vla/runs/v4
elif [ -n "$CK" ] && [ -f $CK/model.safetensors.index.json ]; then
  echo "top-level save missing, using $CK" >> $LOG; M=~/Mohammad/vla/runs/v4/$CK
else
  echo "NO_MODEL" >> $LOG; exit 1
fi
cd ~/Mohammad/pick_place
printf "%s\n" "vla_v4_clean_s5000|--seed 5000 --exec_h 8 --video 4" "vla_v4_pair_s6000|--seed 6000 --pair --exec_h 8 --video 4" > output/vla/runs_v4_g1.txt
printf "%s\n" "vla_v4_noise_s5001|--seed 5001 --noise --exec_h 8 --video 4" > output/vla/runs_v4_g0.txt
output/vla/vla_runs.sh 0 5592 $M output/vla/runs_v4_g0.txt >> $LOG 2>&1 &
output/vla/vla_runs.sh 1 5591 $M output/vla/runs_v4_g1.txt >> $LOG 2>&1; wait
echo "$(date +%T) CHAIN_V6_DONE" >> $LOG
