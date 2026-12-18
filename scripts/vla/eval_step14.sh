#!/usr/bin/env bash
# Denver, both A40s. No training or checkpoint writes.
set -eo pipefail
cd "$HOME/Mohammad/pick_place"
P=$PWD
R="$P/output/vla/step14"
V=$HOME/Mohammad/vla
exec >> "$R/run.log" 2>&1
trap 'rc=$?; echo "$(date -Is) EXIT $rc"; exit "$rc"' EXIT
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU busy"; exit 1; }
.venv/bin/python -B scripts/vla/timing_v7.py
grep -Eq '"g1_prefix_rtc": *true' "$V/runs/v7/config.json"
echo "$(date -Is) BEGIN"
sha256sum scripts/vla/{profile_v7.py,gr00t_bridge_server.py,isaac_vla_scene.py,timing_v7.py,eval_step14.sh} "$R"/profile?.json
worker() (
  set -e
  gpu=$1
  shift
  port=$((5640+gpu))
  export CUDA_VISIBLE_DEVICES=$gpu
  bridge=""
  stop_bridge() {
    if [[ -n "$bridge" ]]; then
      kill "$bridge" 2>/dev/null || true
      wait "$bridge" 2>/dev/null || true
      bridge=""
    fi
  }
  trap stop_bridge EXIT
  for setting in "$@"; do
    steps=${setting: -1}
    for seed in 8000 8001 8002; do
      tag=${setting}_s${seed}
      if [[ -s "$R/$tag.json" ]]; then echo "Skipping existing $tag"; continue; fi
      action_seed=$((140000+seed-8000))
      echo "$(date -Is) GPU $gpu BEGIN $tag policy_seed=$action_seed"
      (
        source "$V/env.sh"
        export CUDA_VISIBLE_DEVICES=$gpu NO_ALBUMENTATIONS_UPDATE=1
        exec .venv/bin/python -u "$P/scripts/vla/gr00t_bridge_server.py" --model-path "$V/runs/v7" \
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
      scripts/isaac/run.sh scripts/vla/isaac_vla_scene.py --export output/deploy/v17b5400 \
        --num_envs 64 --seed "$seed" --exec_h 8 --hand_rate_limit --vla "$port" --vla_rtc 0 3 \
        --vla_delay_samples "output/vla/step14/${setting}_timing.json" --name "step14/$tag" \
        > "$R/isaac_$tag.log" 2>&1
      stop_bridge
      test -s "$R/$tag.json"
      echo "$(date -Is) GPU $gpu DONE $tag"
    done
  done
)
worker 0 d4 d1 stress2 &
a=$!
worker 1 d2 d3 stress4 &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
if (( rc )); then echo "FAILED one or more sweeps"; exit 1; fi
.venv/bin/python -B scripts/vla/report_step14.py --write
echo "$(date -Is) REPORT_DONE"
