#!/usr/bin/env bash
# Step 15 (2026-12-14): fresh-seed confirmation of Step 14 under sensor + camera noise. Denver, both A40s.
# No training, no checkpoint writes. Same mechanisms as eval_step14.sh (measured delay samples, frozen prefix only,
# per-connection action seed matched across conditions).
#   v7d2     v7, 2 denoising steps, measured 2-step timing          (primary, vs v7d4)
#   v7d4     v7, 4 denoising steps, measured 4-step timing          (primary reference)
#   v5pre    v5, 4 steps (its default), measured 4-step timing      (old model, same inference)
#   v7d2at4  v7, 2 steps but the 4-step timing and prefix length    (diagnostic: plan quality at equal delay)
# Seeds 9000-9005 (never used before), 64 envs each = 384 episodes per condition, --noise --vla_img_noise.
set -eo pipefail
cd "$HOME/Mohammad/pick_place"
P=$PWD
R="$P/output/vla/step15"
V=$HOME/Mohammad/vla
T="$P/output/vla/step14"
mkdir -p "$R"
exec >> "$R/run.log" 2>&1
trap 'rc=$?; echo "$(date -Is) EXIT $rc"; exit "$rc"' EXIT
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU busy"; exit 1; }
echo "$(date -Is) BEGIN"
sha256sum scripts/vla/{gr00t_bridge_server.py,isaac_vla_scene.py,eval_step15.sh} "$T"/d{2,4}_timing.json
worker() (
  set -e
  gpu=$1
  shift
  port=$((5650+gpu))
  bridge=""
  stop_bridge() {
    if [[ -n "$bridge" ]]; then kill "$bridge" 2>/dev/null || true; wait "$bridge" 2>/dev/null || true; bridge=""; fi
  }
  trap stop_bridge EXIT
  for cond in "$@"; do
    case $cond in
      v7d2) model=$V/runs/v7; steps=2; timing=$T/d2_timing.json ;;
      v7d4) model=$V/runs/v7; steps=4; timing=$T/d4_timing.json ;;
      v5pre) model=$V/runs/v5; steps=4; timing=$T/d4_timing.json ;;
      v7d2at4) model=$V/runs/v7; steps=2; timing=$T/d4_timing.json ;;
    esac
    for seed in 9000 9001 9002 9003 9004 9005; do
      tag=${cond}_s${seed}
      if [[ -s "$R/$tag.json" ]]; then echo "Skipping existing $tag"; continue; fi
      action_seed=$((150000+seed-9000))
      echo "$(date -Is) GPU $gpu BEGIN $tag steps=$steps policy_seed=$action_seed"
      (
        source "$V/env.sh"
        export CUDA_VISIBLE_DEVICES=$gpu NO_ALBUMENTATIONS_UPDATE=1
        exec .venv/bin/python -u "$P/scripts/vla/gr00t_bridge_server.py" --model-path "$model" \
          --port "$port" --denoise-steps "$steps" --action-seed "$action_seed"
      ) > "$R/bridge_$tag.log" 2>&1 &
      bridge=$!
      for i in $(seq 1 180); do
        if grep -q "READY port $port " "$R/bridge_$tag.log"; then break; fi
        kill -0 "$bridge" || exit 1
        sleep 1
      done
      grep -q "READY port $port " "$R/bridge_$tag.log"
      grep -q "denoising steps $steps, action seed $action_seed" "$R/bridge_$tag.log"
      CUDA_VISIBLE_DEVICES=$gpu scripts/isaac/run.sh scripts/vla/isaac_vla_scene.py --export output/deploy/v17b5400 \
        --num_envs 64 --seed "$seed" --exec_h 8 --hand_rate_limit --noise --vla_img_noise --vla "$port" \
        --vla_rtc 0 3 --vla_delay_samples "$timing" --name "step15/$tag" > "$R/isaac_$tag.log" 2>&1
      stop_bridge
      test -s "$R/$tag.json"
      echo "$(date -Is) GPU $gpu DONE $tag"
    done
  done
)
worker 0 v7d2 v5pre &
a=$!
worker 1 v7d4 v7d2at4 &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
if (( rc )); then echo "FAILED one or more batches"; exit 1; fi
python3 -B scripts/vla/report_step15.py > "$R/report.md"
echo "$(date -Is) REPORT_DONE"
