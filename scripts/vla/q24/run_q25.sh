#!/usr/bin/env bash
# Step 25 test: 6 arms x seeds 10400-10403 on two GPUs (alternating), then analyze_q25.py. Outputs in output/vla/q25/.
set -u
cd "$HOME/Mohammad/pick_place"
r=output/vla/q25
mkdir -p "$r"
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU busy"; exit 1; }
jobs=()
for seed in 10400 10401 10402 10403; do
  for arm in edge_none edge_abstain edge_look fixed_none fixed_round fixed_look; do jobs+=("$arm:$seed"); done
done
run() {  # gpu arm seed
  local gpu=$1 arm=$2 seed=$3 tag=${2}_${3}
  local lay=${arm%%_*} rest=${arm#*_} sel=learned look=none
  [[ $rest == round ]] && sel=round || look=$rest
  [[ -s "$r/$tag.json" ]] && { echo "skip $tag"; return 0; }
  echo "$(date -Is) BEGIN $gpu $tag"
  CUDA_VISIBLE_DEVICES=$gpu PYTHONDONTWRITEBYTECODE=1 scripts/isaac/run.sh scripts/vla/q24/scene_look.py \
    --export output/deploy/v17b5400 --num_envs 64 --seed "$seed" --hand_rate_limit --noise --pair --challenge shape \
    --matched_size --selection "$sel" --layout "$lay" --look "$look" --name "q25/$tag" > "$r/isaac_$tag.log" 2>&1
  if [[ -s "$r/$tag.json" ]]; then echo "$(date -Is) DONE $tag"; else echo "$(date -Is) FAILED $tag"; fi
}
worker() {  # gpu takes every second job
  local gpu=$1 k
  for ((k=gpu; k<${#jobs[@]}; k+=2)); do
    [[ -e "$r/PAUSE" ]] && { echo "PAUSE"; return; }
    IFS=: read -r arm seed <<< "${jobs[$k]}"; run "$gpu" "$arm" "$seed"
  done
}
worker 0 & a=$!
worker 1 & b=$!
wait "$a"; wait "$b"
echo "$(date -Is) ALL_RUNS_DONE"
CUDA_VISIBLE_DEVICES="" ../isaaclab_ws/env_isaaclab/bin/python -B scripts/vla/q24/analyze_q25.py && echo "$(date -Is) REPORT_DONE"
