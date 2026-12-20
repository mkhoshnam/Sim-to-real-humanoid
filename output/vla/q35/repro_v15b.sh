#!/usr/bin/env bash
# Step 35B: frozen v15 default-path check of scripts/isaac/run_policy.py (all opt-in options off). Usage: repro_v15.sh <gpu>
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH
gpu=${1:?gpu}
export CUDA_VISIBLE_DEVICES="$gpu"
name="q35b_repro_v15_g$gpu"
[[ ! -e "output/isaac/$name.json" ]] || { echo "exists $name"; exit 1; }
echo "$(date -Is) start $name"
timeout 1800 scripts/isaac/run.sh scripts/isaac/run_policy.py \
  --export logs/rsl_rl/g1_pick_place/2026-12-11_14-03-05_v15_bodysafe/export \
  --num_envs 64 --push_level 4 --self_collision --seed "$gpu" \
  --appearance_from logs/rsl_rl/g1_pick_place/2026-12-05_08-58-09_v11b/export/deploy_spec.json \
  --name "$name" > "output/vla/q35/$name.log" 2>&1
echo "$(date -Is) done $name rc=$?"
