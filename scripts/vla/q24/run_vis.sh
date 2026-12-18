#!/usr/bin/env bash
# Step 24 visibility diagnostic: re-render the first 1.5 s of the exact Step 22/23 learned-selector scenes and save
# what the selector saw (plus analysis-only geometry). Same seeds and flags as q22 (queue22.py / pilot.sh).
set -eu
cd "$HOME/Mohammad/pick_place"
r=output/vla/q24
mkdir -p "$r"
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU busy"; exit 1; }
run() {  # gpu tag seed extra...
    local gpu=$1 tag=$2 seed=$3; shift 3
    [[ ! -e "$r/$tag.json" ]] || { echo "skip $tag"; return 0; }
    echo "$(date -Is) BEGIN $tag gpu $gpu"
    CUDA_VISIBLE_DEVICES=$gpu PYTHONDONTWRITEBYTECODE=1 scripts/isaac/run.sh scripts/vla/q24/scene_vis.py \
      --export output/deploy/v17b5400 --num_envs 64 --seed "$seed" --hand_rate_limit --name "q24/$tag" \
      --pair --challenge shape --selection learned --seconds 1.5 --dump "$@" > "$r/isaac_$tag.log" 2>&1
    test -s "$r/${tag}_dump.npz"
    echo "$(date -Is) DONE $tag"
}
gpu0() { run 0 size_learned_10200 10200 --noise --matched_size; run 0 size_learned_10202 10202 --noise --matched_size; run 0 learned_9700 9700; }
gpu1() { run 1 size_learned_10201 10201 --noise --matched_size; run 1 size_learned_10203 10203 --noise --matched_size; run 1 learned_9701 9701; }
gpu0 & a=$!
gpu1 & b=$!
wait "$a" && wait "$b"
echo "$(date -Is) ALL_DONE"
