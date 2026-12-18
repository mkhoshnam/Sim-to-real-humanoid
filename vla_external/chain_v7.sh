#!/bin/bash
# After Step 9 (v4): smoke test of the new eval flags -> big fresh-seed test of v3 + v4 + expert (GPUs) while dataset v5
# (rebalanced) is built (CPU) -> train v5 (= v4 recipe, only the data differs) -> big test of v5.
# Big test protocol (all with --hand_rate_limit): clean seeds 8000-8002, noise seeds 8000-8002 (--noise --vla_img_noise),
# pair seeds 8500-8501; 64 envs each.
LOG=~/Mohammad/vla/step10.log; PP=~/Mohammad/pick_place; V=~/Mohammad/vla
until grep -q CHAIN_V6_DONE $V/step9_v4.log 2>/dev/null; do sleep 60; done
echo "$(date +%T) start (v4 chain done)" > $LOG
cd $PP && export PATH=$HOME/.local/bin:$PATH
# 1) smoke test of --hand_rate_limit / --vla_img_noise (8 envs, 4 s, v3)
printf "%s\n" "_smoke_flags|--seed 8999 --seconds 4 --noise --vla_img_noise --hand_rate_limit --save_cam output/vla/_smoke_flags_cam.png" > output/vla/runs_smoke.txt
NENV=8 output/vla/vla_runs.sh 1 5591 $V/runs/v3 output/vla/runs_smoke.txt >> $LOG 2>&1
grep -q "done _smoke_flags" $LOG || { echo "SMOKE_FAILED (see output/vla/run__smoke_flags.log)" >> $LOG; exit 1; }
# 2) dataset v5 (CPU, background) + big test of v3 (GPU 1) and v4 (GPU 0), then the expert
( uv run --with pyarrow --with imageio --with imageio-ffmpeg python scripts/vla/build_dataset.py \
    --raw $V/raw/v1 $V/raw/v2full $V/raw/dagger1 --out $V/datasets/g1_pickplace_v5 --post_success_s 2.0 \
    --drop_dagger_after_success --workers 12 > $V/dataset_v5.log 2>&1 && echo DATASET_OK >> $V/dataset_v5.log ) &
DSPID=$!
big() {  # big <tag>  -> runs file with the 8 big-test runs of one model
  for s in 8000 8001 8002; do echo "big_$1_clean_s$s|--seed $s --exec_h 8 --hand_rate_limit"; done
  for s in 8000 8001 8002; do echo "big_$1_noise_s$s|--seed $s --exec_h 8 --hand_rate_limit --noise --vla_img_noise"; done
  for s in 8500 8501; do echo "big_$1_pair_s$s|--seed $s --pair --exec_h 8 --hand_rate_limit"; done
}
big v3 > output/vla/runs_big_v3.txt; big v4 > output/vla/runs_big_v4.txt; big expert > output/vla/runs_big_expert.txt
sed -i "s/ --vla_img_noise//" output/vla/runs_big_expert.txt  # the expert has its own camera model (--noise)
head -4 output/vla/runs_big_expert.txt > output/vla/runs_big_expert_a.txt; tail -4 output/vla/runs_big_expert.txt > output/vla/runs_big_expert_b.txt
( output/vla/vla_runs.sh 1 5591 $V/runs/v3 output/vla/runs_big_v3.txt; output/vla/vla_runs.sh 1 5591 expert output/vla/runs_big_expert_a.txt ) >> $LOG 2>&1 &
( output/vla/vla_runs.sh 0 5592 $V/runs/v4 output/vla/runs_big_v4.txt; output/vla/vla_runs.sh 0 5592 expert output/vla/runs_big_expert_b.txt ) >> $LOG 2>&1 &
wait
grep -q DATASET_OK $V/dataset_v5.log || { echo "DATASET_V5_FAILED" >> $LOG; exit 1; }
echo "$(date +%T) big test v3/v4/expert done; dataset v5: $(tail -2 $V/dataset_v5.log | head -1)" >> $LOG
# 3) stats + train v5 (from v3 checkpoint-4000, --tune-visual, lr 3e-5, 4000 steps = v4 recipe; only the data differs)
source $V/env.sh
DS=$V/datasets/g1_pickplace_v5
uv run --no-sync python -c "from gr00t.data.stats import generate_stats; generate_stats(\"$DS\")" >> $LOG 2>&1 || { echo STATS_FAILED >> $LOG; exit 1; }
uv run --no-sync python $V/tools/fast_rel_stats.py $DS >> $LOG 2>&1 || { echo RELSTATS_FAILED >> $LOG; exit 1; }
# quota: only ~9-13 GB free with v3 + v4 kept; the final save writes 6.9 GB twice -> delete the checkpoint shards
# as soon as the checkpoint index appears (the top-level copy is identical)
( until ls $V/runs/v5/checkpoint-*/model.safetensors.index.json >/dev/null 2>&1; do sleep 0.2; done; sleep 0.3
  rm -f $V/runs/v5/checkpoint-*/model-*.safetensors; echo "$(date +%T) save watcher: removed checkpoint shards" >> $LOG ) &
WPID=$!
export CUDA_VISIBLE_DEVICES=0,1
echo "$(date +%T) train v5" >> $LOG
uv run --no-sync torchrun --nproc_per_node=2 --master_port=29521 $V/tools/launch_finetune_testonly.py \
  --base-model-path $V/runs/v3/checkpoint-4000 --dataset-path $DS --embodiment-tag REAL_G1 \
  --modality-config-path $V/tools/real_g1_config.py --num-gpus 2 \
  --output-dir $V/runs/v5 --max-steps 4000 --save-steps 100000 --save-total-limit 1 --save-only-model \
  --learning-rate 3e-5 --global-batch-size 32 --dataloader-num-workers 8 --no-use-wandb --tune-visual \
  --color-jitter-params brightness 0.3 contrast 0.3 saturation 0.15 hue 0.0 > $V/step10_v5_train.log 2>&1
RC=$?; echo "$(date +%T) TRAIN_EXIT $RC" >> $LOG; kill $WPID 2>/dev/null
[ $RC -eq 0 ] && [ -f $V/runs/v5/model.safetensors.index.json ] || { echo NO_V5_MODEL >> $LOG; exit 1; }
# 4) big test of v5 (split over both GPUs)
cd $PP
big v5 > output/vla/runs_big_v5.txt; head -4 output/vla/runs_big_v5.txt > output/vla/runs_big_v5_a.txt; tail -4 output/vla/runs_big_v5.txt > output/vla/runs_big_v5_b.txt
output/vla/vla_runs.sh 1 5591 $V/runs/v5 output/vla/runs_big_v5_a.txt >> $LOG 2>&1 &
output/vla/vla_runs.sh 0 5592 $V/runs/v5 output/vla/runs_big_v5_b.txt >> $LOG 2>&1 &
wait
echo "$(date +%T) CHAIN_V7_DONE" >> $LOG
