#!/usr/bin/env bash
set -eu
cd "$HOME/Mohammad/pick_place"
r=output/vla/q22
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || exit 1
trial() {
    local gpu=$1 seed=$((9700+$1))
    local tag=learned_$seed
    [[ ! -e "$r/$tag.json" ]] || return 1
    echo "$(date -Is) BEGIN $tag gpu $gpu"
    CUDA_VISIBLE_DEVICES=$gpu PYTHONDONTWRITEBYTECODE=1 scripts/isaac/run.sh scripts/vla/q22/scene.py --export output/deploy/v17b5400 --num_envs 64 --seed "$seed" --hand_rate_limit --pair --challenge shape --selection learned --name q22/$tag >"$r/$tag.log" 2>&1
    test -s "$r/$tag.json"
    echo "$(date -Is) DONE $tag"
}
trial 0 & a=$!
trial 1 & b=$!
wait "$a" && wait "$b"
