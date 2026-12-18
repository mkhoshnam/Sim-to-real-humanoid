#!/usr/bin/env bash
# Step 26b matched comparison: arms none/look x timing legacy/fixed, edge layout, seeds 10400-10403, 3 repeats each,
# repeats alternate GPUs (opposite order on alternate seeds). 48 traced runs into output/vla/q26b/.
set -u
cd "$HOME/Mohammad/pick_place"
r=output/vla/q26b
mkdir -p "$r"
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU busy"; exit 1; }
PY=../isaaclab_ws/env_isaaclab/bin/python
{
  echo "{"
  echo "\"date\": \"$(date -Is)\", \"host\": \"$(hostname)\","
  echo "\"gpus\": \"$(nvidia-smi -L | tr '\n' ';')\","
  echo "\"driver\": \"$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)\","
  echo "\"sha256\": {"
  for f in scripts/vla/q24/scene_look.py scripts/vla/q24/look.py scripts/vla/q24/look_t.py scripts/vla/q24/layout.py \
           scripts/vla/q22/identity.py scripts/vla/q22/vision.py output/vla/q22/shape.pt scripts/vla/q16/challenges.py \
           src/g1pp/perception.py src/g1pp/imu.py src/g1pp/runtime.py output/deploy/v17b5400/policy.onnx \
           output/deploy/v17b5400/deploy_spec.json; do
    echo "  \"$f\": \"$(sha256sum "$f" | cut -d' ' -f1)\","
  done
  echo "  \"_\": \"\"},"
  echo "\"versions\": \"$($PY -c 'import torch,numpy,sys;print("python",sys.version.split()[0],"torch",torch.__version__,"cuda",torch.version.cuda,"numpy",numpy.__version__)' 2>/dev/null)\","
  echo "\"command\": \"scripts/isaac/run.sh scripts/vla/q24/scene_look.py --export output/deploy/v17b5400 --num_envs 64 --seed SEED --hand_rate_limit --noise --pair --challenge shape --matched_size --selection learned --layout edge --look LOOK --timing TIMING --trace --name q26b/TAG\""
  echo "}"
} > "$r/provenance.json"
# job lists per GPU: rep k of (arm, seed) goes to GPU (k + seed_index) % 2
j0=(); j1=()
si=0
for seed in 10400 10401 10402 10403; do
  for rep in 0 1 2; do
    for arm in none_legacy none_fixed look_legacy look_fixed; do
      if (( (rep + si) % 2 == 0 )); then j0+=("$arm:$seed:$rep"); else j1+=("$arm:$seed:$rep"); fi
    done
  done
  si=$((si+1))
done
run() {  # gpu arm seed rep
  local gpu=$1 arm=$2 seed=$3 rep=$4 tag=${2}_${3}_r${4}
  local look=${arm%%_*} timing=${arm#*_}
  [[ -s "$r/$tag.json" ]] && { echo "skip $tag"; return 0; }
  echo "$(date -Is) BEGIN g$gpu $tag"
  CUDA_VISIBLE_DEVICES=$gpu PYTHONDONTWRITEBYTECODE=1 scripts/isaac/run.sh scripts/vla/q24/scene_look.py \
    --export output/deploy/v17b5400 --num_envs 64 --seed "$seed" --hand_rate_limit --noise --pair --challenge shape \
    --matched_size --selection learned --layout edge --look "$look" --timing "$timing" --trace --name "q26b/$tag" \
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
