#!/bin/bash
# Step 8 (DAgger round 1): wait for the DAgger data -> dataset v3 (raw v1 + v2full + dagger1 twice) -> stats ->
# fine-tune v3 from v2 (2 GPUs if GPU 0 is free) -> dedupe the saved model -> eval (seeds 5000/5001 + pair 6000).
LOG=~/Mohammad/vla/step8_v3.log; PG=~/Mohammad/pick_place/output/vla/dagger_logs/progress.txt
until [ "$(grep -c DAGGER_DONE $PG 2>/dev/null)" -ge 2 ]; do sleep 60; done
echo "$(date +%T) dagger done: $(ls ~/Mohammad/vla/raw/dagger1/*.json | wc -l) episodes" > $LOG
DS=~/Mohammad/vla/datasets/g1_pickplace_v3
cd ~/Mohammad/pick_place && export PATH=$HOME/.local/bin:$PATH
uv run --with pyarrow python scripts/vla/build_dataset.py --raw ~/Mohammad/vla/raw/v1 ~/Mohammad/vla/raw/v2full \
  ~/Mohammad/vla/raw/dagger1 ~/Mohammad/vla/raw/dagger1 --out $DS >> $LOG 2>&1 || { echo BUILD_FAILED >> $LOG; exit 1; }
rm -rf ~/Mohammad/vla/datasets/g1_pickplace_v2
source ~/Mohammad/vla/env.sh
uv run --no-sync python -c "from gr00t.data.stats import generate_stats; generate_stats(\"$DS\")" >> $LOG 2>&1 || { echo STATS_FAILED >> $LOG; exit 1; }
uv run --no-sync python ~/Mohammad/vla/tools/fast_rel_stats.py $DS >> $LOG 2>&1 || { echo RELSTATS_FAILED >> $LOG; exit 1; }
G0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
if [ "$G0" -lt 1000 ]; then export CUDA_VISIBLE_DEVICES=0,1; NG=2; else export CUDA_VISIBLE_DEVICES=1; NG=1; fi
echo "$(date +%T) train v3 on GPUs $CUDA_VISIBLE_DEVICES" >> $LOG
uv run --no-sync torchrun --nproc_per_node=$NG --master_port=29518 ~/Mohammad/vla/tools/launch_finetune_testonly.py \
  --base-model-path ~/Mohammad/vla/runs/v2/checkpoint-8000 \
  --dataset-path $DS --embodiment-tag REAL_G1 \
  --modality-config-path ~/Mohammad/vla/tools/real_g1_config.py --num-gpus $NG \
  --output-dir ~/Mohammad/vla/runs/v3 --max-steps 4000 --save-steps 100000 --save-total-limit 1 --save-only-model \
  --learning-rate 5e-5 --global-batch-size 32 --dataloader-num-workers 8 --no-use-wandb \
  --color-jitter-params brightness 0.3 contrast 0.3 saturation 0.15 hue 0.0 > ~/Mohammad/vla/step8_v3_train.log 2>&1
RC=$?; echo "$(date +%T) TRAIN_EXIT $RC" >> $LOG
[ $RC -eq 0 ] && [ -f ~/Mohammad/vla/runs/v3/model.safetensors.index.json ] || exit 1
cd ~/Mohammad/vla/runs/v3 && CK=$(ls -d checkpoint-* | head -1)
for f in model-*.safetensors; do [ -f $CK/$f ] && cmp -s $f $CK/$f && ln -f $CK/$f $f; done  # identical copies -> hardlinks
cd ~/Mohammad/pick_place
printf "%s\n" "vla_v3_clean_s5000|--seed 5000 --exec_h 8 --video 4" "vla_v3_pair_s6000|--seed 6000 --pair --exec_h 8 --video 4" > output/vla/runs_v3_g1.txt
printf "%s\n" "vla_v3_noise_s5001|--seed 5001 --noise --exec_h 8 --video 4" > output/vla/runs_v3_g0.txt
G0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
if [ "$G0" -lt 1000 ]; then
  output/vla/vla_runs.sh 0 5592 ~/Mohammad/vla/runs/v3 output/vla/runs_v3_g0.txt >> $LOG 2>&1 &
  output/vla/vla_runs.sh 1 5591 ~/Mohammad/vla/runs/v3 output/vla/runs_v3_g1.txt >> $LOG 2>&1; wait
else
  cat output/vla/runs_v3_g0.txt >> output/vla/runs_v3_g1.txt
  output/vla/vla_runs.sh 1 5591 ~/Mohammad/vla/runs/v3 output/vla/runs_v3_g1.txt >> $LOG 2>&1
fi
echo "$(date +%T) CHAIN_V5_DONE" >> $LOG
