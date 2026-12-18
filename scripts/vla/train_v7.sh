#!/usr/bin/env bash
# Denver only. All previous weights stay in place. Save the HF export once.
set -eo pipefail
V=$HOME/Mohammad/vla
P=$HOME/Mohammad/pick_place
cd "$P"
[[ ! -e "$V/runs/v7" && ! -e "$V/step13.log" ]] || { echo "Existing v7 output, refusing to overwrite"; exit 1; }
exec >> "$V/step13.log" 2>&1
trap 'rc=$?; echo "$(date -Is) EXIT $rc"; exit "$rc"' EXIT
echo "$(date -Is) preflight"
nvidia-smi --query-gpu=index,name,memory.used --format=csv
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU busy"; exit 1; }
source "$V/env.sh"
export CUDA_VISIBLE_DEVICES=0,1 NO_ALBUMENTATIONS_UPDATE=1
export GR00T_ALLOW_PADDING=1 GR00T_DATA_SEED=7 GR00T_G1_PREFIX=1
export GR00T_PHASE_WEIGHTS=$V/datasets/g1_pickplace_v5/meta/phase_weights.json
test -s "$GR00T_PHASE_WEIGHTS"
uv run --no-sync python "$P/scripts/vla/check_prefix.py"
git rev-parse HEAD
git diff -- gr00t > "$V/step13_gr00t.patch"
sha256sum "$V/step13_gr00t.patch" "$GR00T_PHASE_WEIGHTS" "$P/scripts/vla/train_v7.sh" "$V/tools/"{launch_finetune_testonly,real_g1_config}.py
echo "$(date -Is) TRAIN v7"
uv run --no-sync torchrun --nproc_per_node=2 --master_port=29523 "$V/tools/launch_finetune_testonly.py" \
  --base-model-path "$V/runs/v5/checkpoint-4000" --dataset-path "$V/datasets/g1_pickplace_v5" --embodiment-tag REAL_G1 \
  --modality-config-path "$V/tools/real_g1_config.py" --num-gpus 2 \
  --output-dir "$V/runs/v7" --max-steps 6000 --save-steps 100000 --save-total-limit 1 --save-only-model \
  --learning-rate 3e-5 --global-batch-size 32 --dataloader-num-workers 8 --no-use-wandb --tune-visual \
  --color-jitter-params brightness 0.3 contrast 0.3 saturation 0.15 hue 0.0 > "$V/step13_v7_train.log" 2>&1
echo "$(date -Is) TRAIN_EXIT 0"
test -s "$V/runs/v7/model.safetensors.index.json"
grep -Eq '"g1_prefix_rtc": *true' "$V/runs/v7/config.json"
unset GR00T_ALLOW_PADDING GR00T_DATA_SEED GR00T_G1_PREFIX GR00T_PHASE_WEIGHTS
cd "$P"
bash scripts/vla/eval_v7.sh
