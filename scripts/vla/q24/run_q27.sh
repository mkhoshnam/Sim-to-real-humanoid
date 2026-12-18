#!/usr/bin/env bash
# Step 27 confirmation: arms none/abstain/always/wait/look/look_rel (timing q27, per-layout sizes), edge layout,
# fresh seeds 10700-10707, 3 repeats each, repeats alternate GPUs (opposite order on alternate seeds). 144 traced
# runs into output/vla/q27/. Protocol: NOTES.md step27.
set -u
cd "$HOME/Mohammad/pick_place"
r=output/vla/q27
mkdir -p "$r"
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU busy"; exit 1; }
PY=../isaaclab_ws/env_isaaclab/bin/python
{
  echo "{"
  echo "\"date\": \"$(date -Is)\", \"host\": \"$(hostname)\","
  echo "\"gpus\": \"$(nvidia-smi -L | tr '\n' ';')\","
  echo "\"driver\": \"$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)\","
  echo "\"sha256\": {"
  for f in scripts/vla/q24/scene_look.py scripts/vla/q24/look.py scripts/vla/q24/look_t.py scripts/vla/q24/look_q27.py scripts/vla/q24/layout.py \
           scripts/vla/q22/identity.py scripts/vla/q22/vision.py output/vla/q22/shape.pt scripts/vla/q16/challenges.py \
           src/g1pp/perception.py src/g1pp/imu.py src/g1pp/runtime.py output/deploy/v17b5400/policy.onnx \
           output/deploy/v17b5400/deploy_spec.json; do
    echo "  \"$f\": \"$(sha256sum "$f" | cut -d' ' -f1)\","
  done
  echo "  \"_\": \"\"},"
  echo "\"versions\": \"$($PY -c 'import torch,numpy,sys;print("python",sys.version.split()[0],"torch",torch.__version__,"cuda",torch.version.cuda,"numpy",numpy.__version__)' 2>/dev/null)\","
  echo "\"command\": \"scripts/isaac/run.sh scripts/vla/q24/scene_look.py --export output/deploy/v17b5400 --num_envs 64 --seed SEED --hand_rate_limit --noise --pair --challenge shape --matched_size --selection learned --layout edge --size_rng --look LOOK --timing q27 --stale_first STALE --trace --name q27/TAG\""
  echo "}"
} > "$r/provenance.json"
# job lists per GPU: rep k of (arm, seed) goes to GPU (k + seed_index) % 2
j0=(); j1=()
si=0
for seed in 10700 10701 10702 10703 10704 10705 10706 10707; do
  for rep in 0 1 2; do
    for arm in none abstain always wait look look_rel; do
      if (( (rep + si) % 2 == 0 )); then j0+=("$arm:$seed:$rep"); else j1+=("$arm:$seed:$rep"); fi
    done
  done
  si=$((si+1))
done
run() {  # gpu arm seed rep
  local gpu=$1 arm=$2 seed=$3 rep=$4 tag=${2}_${3}_r${4}
  local look=${arm%%_*} stale=abstain; [[ $arm == look_rel ]] && stale=release
  [[ -s "$r/$tag.json" ]] && { echo "skip $tag"; return 0; }
  echo "$(date -Is) BEGIN g$gpu $tag"
  CUDA_VISIBLE_DEVICES=$gpu PYTHONDONTWRITEBYTECODE=1 scripts/isaac/run.sh scripts/vla/q24/scene_look.py \
    --export output/deploy/v17b5400 --num_envs 64 --seed "$seed" --hand_rate_limit --noise --pair --challenge shape \
    --matched_size --size_rng --selection learned --layout edge --look "$look" --timing q27 --stale_first "$stale" --trace \
    --name "q27/$tag" \
    > "$r/isaac_$tag.log" 2>&1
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
