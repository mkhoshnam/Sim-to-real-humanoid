#!/usr/bin/env bash
# Step 31A2: robustness of the task-done hold (protocol: NOTES.md step31a2). Reference system v17b + look_raise_abs,
# hold off (_n) / on (_h), each stress separately, fresh seeds 11200-11207, 2 repeats, --noise as always:
#   cam   --cam_lat_extra 3 --cam_drop 0.2     light --light 250     phys --arm_kp_scale 0.7     occl --occlude 1.0
# Repeat 0 records traces with orientations and bodies (logging only). 128 runs into output/vla/q31a2/. No promotion.
set -u
cd "$HOME/Mohammad/pick_place"
r=output/vla/q31a2
mkdir -p "$r"
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU busy"; exit 1; }
PY=../isaaclab_ws/env_isaaclab/bin/python
EXPORT=output/deploy/v17b5400
declare -A MODE=([n]="" [h]="--done_hold")
declare -A STRESS=([cam]="--cam_lat_extra 3 --cam_drop 0.2" [light]="--light 250" [phys]="--arm_kp_scale 0.7" [occl]="--occlude 1.0")
LOOK="--look look --clear raise --rule abs"
ORDER=(cam_n cam_h light_n light_h phys_n phys_h occl_n occl_h)
{
  echo "{"
  echo "\"date\": \"$(date -Is)\", \"host\": \"$(hostname)\","
  echo "\"gpus\": \"$(nvidia-smi -L | tr '\n' ';')\","
  echo "\"driver\": \"$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)\","
  echo "\"sha256\": {"
  for f in scripts/vla/q24/scene_look.py scripts/vla/q24/done_trigger.py output/vla/q30/right_grasp_chain.json \
           scripts/vla/q24/look.py scripts/vla/q24/look_t.py scripts/vla/q24/look_q27.py scripts/vla/q24/look_q28.py \
           output/vla/q28/hold_steps.json scripts/vla/q24/analyze_q31a2.py scripts/vla/q24/layout.py \
           scripts/vla/q22/identity.py scripts/vla/q22/vision.py output/vla/q22/shape.pt scripts/vla/q16/challenges.py \
           src/g1pp/perception.py src/g1pp/imu.py src/g1pp/runtime.py src/g1pp/safety.py \
           output/deploy/v17b5400/policy.onnx output/deploy/v17b5400/deploy_spec.json; do
    echo "  \"$f\": \"$(sha256sum "$f" | cut -d' ' -f1)\","
  done
  echo "  \"_\": \"\"},"
  echo "\"arms\": {"
  for a in "${ORDER[@]}"; do echo "  \"$a\": \"--export $EXPORT $LOOK ${STRESS[${a%_*}]} ${MODE[${a#*_}]}\","; done
  echo "  \"_\": \"\"},"
  echo "\"command\": \"scripts/isaac/run.sh scripts/vla/q24/scene_look.py --export EXPORT --num_envs 64 --seed SEED --hand_rate_limit --noise --pair --challenge shape --matched_size --size_rng --selection learned --layout edge --timing q28 --cand_meta $LOOK STRESS_ARGS [--done_hold] [--trace --diag_quat --diag_bodies on repeat 0] --name q31a2/TAG\""
  echo "}"
} > "$r/provenance.json"
# a (seed, repeat) cell keeps all eight arms on one GPU, alternating by seed and repeat; arm order rotates with the seed
j0=(); j1=()
si=0
for seed in 11200 11201 11202 11203 11204 11205 11206 11207; do
  for rep in 0 1; do
    for k in 0 1 2 3 4 5 6 7; do
      arm=${ORDER[$(( (k + 2 * si) % 8 ))]}
      if (( (rep + si) % 2 == 0 )); then j0+=("$arm:$seed:$rep"); else j1+=("$arm:$seed:$rep"); fi
    done
  done
  si=$((si+1))
done
run() {  # gpu arm seed rep
  local gpu=$1 arm=$2 seed=$3 rep=$4
  local tag=${arm}_${seed}_r${rep} st=${arm%_*} mode=${arm#*_}
  local tr=""; [[ $rep == 0 ]] && tr="--trace --diag_quat --diag_bodies"
  [[ -s "$r/$tag.json" ]] && { echo "skip $tag"; return 0; }
  echo "$(date -Is) BEGIN g$gpu $tag"
  CUDA_VISIBLE_DEVICES=$gpu PYTHONDONTWRITEBYTECODE=1 scripts/isaac/run.sh scripts/vla/q24/scene_look.py \
    --export "$EXPORT" --num_envs 64 --seed "$seed" --hand_rate_limit --noise --pair --challenge shape \
    --matched_size --size_rng --selection learned --layout edge --timing q28 --cand_meta $LOOK ${STRESS[$st]} ${MODE[$mode]} $tr \
    --name "q31a2/$tag" > "$r/isaac_$tag.log" 2>&1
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
$PY -B scripts/vla/q24/analyze_q31a2.py > "$r/analyze.log" 2>&1 && echo "$(date -Is) REPORT_DONE" || echo "$(date -Is) ANALYSIS_FAILED"
