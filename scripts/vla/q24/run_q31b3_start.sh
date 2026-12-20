#!/usr/bin/env bash
# Two short diagnostic runs on each device, followed by the frozen default-path check.
set -euo pipefail
cd "$(dirname "$0")/../../.."
gpu=${1:?pass 0 or 1}
case "$gpu" in
  0) order=(default encoder) ;;
  1) order=(encoder default) ;;
  *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="$gpu"
out=output/vla/q31b3/start
mkdir -p "$out"
trap 'echo "$(date -Is) exit=$? gpu=$gpu"' EXIT
for arm in "${order[@]}" repro; do
  name="q31b3_${arm}_g$gpu"
  [[ ! -e "$out/$name.log" && ! -e "output/isaac/$name.json" ]] || { echo "Existing $name, abort"; exit 1; }
  echo "$(date -Is) start $name"
  if [[ "$arm" == repro ]]; then
    flags=(--export logs/rsl_rl/g1_pick_place/2026-12-11_14-03-05_v15_bodysafe/export
           --num_envs 64 --push_level 4 --self_collision --seed "$gpu"
           --appearance_from logs/rsl_rl/g1_pick_place/2026-12-05_08-58-09_v11b/export/deploy_spec.json)
  else
    flags=(--export output/deploy/v17b5400 --num_envs 128 --seconds 1 --seed 1
           --init_from output/vla/q31b2/runs/mj_v17b_cyl46x70_s1_init.npz --object cyl:0.046x0.070
           --trace "$out/$name.npz" --no_delay --latency 2 --frame_period 2 --nominal_colors)
    if [[ "$arm" == encoder ]]; then flags+=(--start_arm_from_encoder); fi
  fi
  timeout 1800 scripts/isaac/run.sh scripts/isaac/run_policy.py "${flags[@]}" --name "$name" >"$out/$name.log" 2>&1
  test -s "output/isaac/$name.json"
  if [[ "$arm" != repro ]]; then test -s "$out/$name.npz"; fi
  echo "$(date -Is) complete $name"
done
