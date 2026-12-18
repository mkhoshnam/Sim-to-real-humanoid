#!/usr/bin/env bash
set -eo pipefail
V=$HOME/Mohammad/vla
P=$HOME/Mohammad/pick_place
Q=$P/scripts/vla/q16
R=$P/output/vla/q16
DS=$V/datasets/g1_pickplace_v8
[[ ! -e "$V/runs/v8" && ! -e "$R/train.log" ]] || exit 1
source "$V/env.sh"
export NO_ALBUMENTATIONS_UPDATE=1 PYTHONDONTWRITEBYTECODE=1
export GR00T_ALLOW_PADDING=1 GR00T_DATA_SEED=8 GR00T_G1_PREFIX=1 Q16_TICKS="$1"
export GR00T_PHASE_WEIGHTS=$DS/meta/phase_weights.json
test -s "$GR00T_PHASE_WEIGHTS"
export CUDA_VISIBLE_DEVICES=""
git rev-parse HEAD
git diff -- gr00t > "$R/gr00t.patch"
sha256sum "$R/gr00t.patch" "$GR00T_PHASE_WEIGHTS" "$Q/train.sh" "$Q/train_entry.py" "$V/tools/"{launch_finetune_testonly,real_g1_config}.py
.venv/bin/python "$P/scripts/vla/check_prefix.py"
.venv/bin/python -u "$V/tools/fast_rel_stats.py" "$DS" > "$R/stats.log" 2>&1
export CUDA_VISIBLE_DEVICES=0,1
[[ ! -e "$R/PAUSE" && ! -e "$V/runs/v8" ]] || exit 1
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU busy"; exit 1; }
cd "$Q"
"$P/.venv/bin/python" -B -c "from stages import capacity; capacity(7100000000)"
cd "$V/Isaac-GR00T"
echo "$(date -Is) training v8"
.venv/bin/torchrun --nproc_per_node=2 --master_port=29526 "$Q/train_entry.py" \
  --base-model-path "$R/v7_base" --dataset-path "$DS" --embodiment-tag REAL_G1 \
  --modality-config-path "$V/tools/real_g1_config.py" --num-gpus 2 \
  --output-dir "$V/runs/v8" --max-steps 3000 --save-steps 100000 --save-total-limit 1 --save-only-model \
  --learning-rate 1e-5 --global-batch-size 32 --dataloader-num-workers 8 --no-use-wandb --tune-visual \
  --color-jitter-params brightness 0.3 contrast 0.3 saturation 0.15 hue 0.0 > "$R/train.log" 2>&1
test -s "$V/runs/v8/model.safetensors.index.json"
grep -Eq '"g1_prefix_rtc": *true' "$V/runs/v8/config.json"
(cd "$V/runs/v8" && sha256sum model*.safetensors model*.index.json config.json > "$R/v8.sha256")
echo "$(date -Is) v8 saved"
