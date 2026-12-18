#!/bin/bash
# VLA Step 4: fine-tune GR00T N1.7 action head (VLM frozen) on the v17b Isaac demos, REAL_G1 pretrained head. GPU 1.
# Backbone processor: test-only Qwen3-VL-2B stand-in (no HF token for gated Cosmos-Reason2-2B); all weights = GR00T ckpt.
# No hue jitter (instructions name colours). Checkpoints: model only (12.6 GB each), keep 1 (disk quota).
source ~/Mohammad/vla/env.sh
RUN=${1:-v1}; STEPS=${2:-10000}
uv run --no-sync python ~/Mohammad/vla/tools/launch_finetune_testonly.py \
  --base-model-path ~/Mohammad/vla/checkpoints/GR00T-N1.7-3B_TESTONLY_qwenproc \
  --dataset-path ~/Mohammad/vla/datasets/g1_pickplace_v1 --embodiment-tag REAL_G1 \
  --modality-config-path ~/Mohammad/vla/tools/real_g1_config.py --num-gpus 1 \
  --output-dir ~/Mohammad/vla/runs/$RUN --max-steps $STEPS --save-steps 2000 --save-total-limit 1 --save-only-model \
  --global-batch-size 32 --dataloader-num-workers 8 --no-use-wandb \
  --color-jitter-params brightness 0.3 contrast 0.3 saturation 0.15 hue 0.0
echo TRAIN_EXIT $?
