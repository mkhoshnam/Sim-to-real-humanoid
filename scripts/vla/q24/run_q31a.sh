#!/usr/bin/env bash
# Step 31A live test: robot-side task-done hold (--done_hold) on both frozen experts (protocol: NOTES.md step31a-live).
# Same configuration as Step 30 Phase 4 with the look_raise_abs reference controller, fresh seeds 11100-11107, 3 repeats.
#   v17b_n / v19c_n   look_raise_abs, no hold
#   v17b_h / v19c_h   look_raise_abs + --done_hold
# Repeat 0 records traces with orientations and bodies (logging only). 96 runs into output/vla/q31a/. No promotion.
set -u
cd "$HOME/Mohammad/pick_place"
r=output/vla/q31a
mkdir -p "$r"
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU busy"; exit 1; }
PY=../isaaclab_ws/env_isaaclab/bin/python
declare -A EXP=([v17b]=output/deploy/v17b5400 [v19c]=output/deploy/v19c6199)
declare -A MODE=([n]="" [h]="--done_hold")
LOOK="--look look --clear raise --rule abs"
ORDER=(v17b_n v17b_h v19c_n v19c_h)
{
  echo "{"
  echo "\"date\": \"$(date -Is)\", \"host\": \"$(hostname)\","
  echo "\"gpus\": \"$(nvidia-smi -L | tr '\n' ';')\","
  echo "\"driver\": \"$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)\","
  echo "\"sha256\": {"
  for f in scripts/vla/q24/scene_look.py scripts/vla/q24/done_trigger.py output/vla/q30/right_grasp_chain.json \
           scripts/vla/q24/look.py scripts/vla/q24/look_t.py scripts/vla/q24/look_q27.py scripts/vla/q24/look_q28.py \
           output/vla/q28/hold_steps.json scripts/vla/q24/analyze_q31a.py scripts/vla/q24/layout.py \
           scripts/vla/q22/identity.py scripts/vla/q22/vision.py output/vla/q22/shape.pt scripts/vla/q16/challenges.py \
           src/g1pp/perception.py src/g1pp/imu.py src/g1pp/runtime.py src/g1pp/safety.py \
           output/deploy/v17b5400/policy.onnx output/deploy/v17b5400/deploy_spec.json \
           output/deploy/v19c6199/policy.onnx output/deploy/v19c6199/deploy_spec.json; do
    echo "  \"$f\": \"$(sha256sum "$f" | cut -d' ' -f1)\","
  done
  echo "  \"_\": \"\"},"
  echo "\"arms\": {"
  for a in "${ORDER[@]}"; do echo "  \"$a\": \"--export ${EXP[${a%_*}]} $LOOK ${MODE[${a#*_}]}\","; done
  echo "  \"_\": \"\"},"
  echo "\"command\": \"scripts/isaac/run.sh scripts/vla/q24/scene_look.py --export EXPORT --num_envs 64 --seed SEED --hand_rate_limit --noise --pair --challenge shape --matched_size --size_rng --selection learned --layout edge --timing q28 --cand_meta $LOOK [--done_hold] [--trace --diag_quat --diag_bodies on repeat 0] --name q31a/TAG\""
  echo "}"
} > "$r/provenance.json"
# a (seed, repeat) cell keeps all four arms on one GPU, alternating by seed and repeat; arm order rotates with the seed
j0=(); j1=()
si=0
for seed in 11100 11101 11102 11103 11104 11105 11106 11107; do
  for rep in 0 1 2; do
    for k in 0 1 2 3; do
      arm=${ORDER[$(( (k + si) % 4 ))]}
      if (( (rep + si) % 2 == 0 )); then j0+=("$arm:$seed:$rep"); else j1+=("$arm:$seed:$rep"); fi
    done
  done
  si=$((si+1))
done
run() {  # gpu arm seed rep
  local gpu=$1 arm=$2 seed=$3 rep=$4
  local tag=${arm}_${seed}_r${rep} pol=${arm%_*} mode=${arm#*_}
  local tr=""; [[ $rep == 0 ]] && tr="--trace --diag_quat --diag_bodies"
  [[ -s "$r/$tag.json" ]] && { echo "skip $tag"; return 0; }
  echo "$(date -Is) BEGIN g$gpu $tag"
  CUDA_VISIBLE_DEVICES=$gpu PYTHONDONTWRITEBYTECODE=1 scripts/isaac/run.sh scripts/vla/q24/scene_look.py \
    --export "${EXP[$pol]}" --num_envs 64 --seed "$seed" --hand_rate_limit --noise --pair --challenge shape \
    --matched_size --size_rng --selection learned --layout edge --timing q28 --cand_meta $LOOK ${MODE[$mode]} $tr \
    --name "q31a/$tag" > "$r/isaac_$tag.log" 2>&1
  if [[ -s "$r/$tag.json" ]]; then echo "$(date -Is) DONE $tag"; else echo "$(date -Is) FAILED $tag"; fi
}
worker() {
  local gpu=$1; shift
  local j
  for j in "$@"; do
    [[ -e "$r/PAUSE" ]] && { echo "PAUSE"; return; }
    IFS=: read -r arm seed rep <<< "$j"; run "$gpu" "$arm" "$seed" "$rep"
  done
}
echo "GPU0: ${#j0[@]} jobs, GPU1: ${#j1[@]} jobs"
worker 0 "${j0[@]}" & a=$!
worker 1 "${j1[@]}" & b=$!
wait "$a"; wait "$b"
echo "$(date -Is) ALL_RUNS_DONE"
$PY -B scripts/vla/q24/analyze_q31a.py > "$r/analyze.log" 2>&1 && echo "$(date -Is) REPORT_DONE" || echo "$(date -Is) ANALYSIS_FAILED"
