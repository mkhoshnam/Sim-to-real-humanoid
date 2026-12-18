#!/usr/bin/env bash
# Step 26 reproducibility audit: frozen always-act config (learned selector, look none) on seeds 10400-10403 x layouts
# edge/fixed x 3 repeats on EACH GPU (48 batches, 3072 episodes), per-step traces (--trace). Both GPUs run the same job
# list in the same order, so GPU and arm are never confounded. Outputs in output/vla/q26/.
set -u
cd "$HOME/Mohammad/pick_place"
r=output/vla/q26
mkdir -p "$r"
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU busy"; exit 1; }
PY=../isaaclab_ws/env_isaaclab/bin/python
# provenance: exact sources, model, GPUs, versions, command
{
  echo "{"
  echo "\"date\": \"$(date -Is)\", \"host\": \"$(hostname)\","
  echo "\"gpus\": \"$(nvidia-smi -L | tr '\n' ';')\","
  echo "\"driver\": \"$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)\","
  echo "\"sha256\": {"
  for f in scripts/vla/q24/scene_look.py scripts/vla/q24/look.py scripts/vla/q24/layout.py scripts/vla/q22/identity.py \
           scripts/vla/q22/vision.py output/vla/q22/shape.pt scripts/vla/q16/challenges.py src/g1pp/perception.py \
           src/g1pp/imu.py src/g1pp/runtime.py output/deploy/v17b5400/policy.onnx output/deploy/v17b5400/deploy_spec.json; do
    echo "  \"$f\": \"$(sha256sum "$f" | cut -d' ' -f1)\","
  done
  echo "  \"_\": \"\"},"
  echo "\"versions\": \"$($PY -c 'import torch,numpy,sys;print("python",sys.version.split()[0],"torch",torch.__version__,"cuda",torch.version.cuda,"numpy",numpy.__version__)' 2>/dev/null)\","
  echo "\"isaac_packages\": \"$(ls ../isaaclab_ws/env_isaaclab/lib/python3*/site-packages | grep -E '^(isaacsim|isaaclab)[-_].*dist-info$' | tr '\n' ' ')\","
  echo "\"command\": \"scripts/isaac/run.sh scripts/vla/q24/scene_look.py --export output/deploy/v17b5400 --num_envs 64 --seed SEED --hand_rate_limit --noise --pair --challenge shape --matched_size --selection learned --layout LAYOUT --look none --trace --name q26/TAG\""
  echo "}"
} > "$r/provenance.json"
jobs=()
for rep in 0 1 2; do for lay in edge fixed; do for seed in 10400 10401 10402 10403; do jobs+=("$lay:$seed:$rep"); done; done; done
run() {  # gpu layout seed rep
  local gpu=$1 lay=$2 seed=$3 rep=$4 tag=${2}_${3}_g${1}_r${4}
  [[ -s "$r/$tag.json" ]] && { echo "skip $tag"; return 0; }
  echo "$(date -Is) BEGIN $tag"
  CUDA_VISIBLE_DEVICES=$gpu PYTHONDONTWRITEBYTECODE=1 scripts/isaac/run.sh scripts/vla/q24/scene_look.py \
    --export output/deploy/v17b5400 --num_envs 64 --seed "$seed" --hand_rate_limit --noise --pair --challenge shape \
    --matched_size --selection learned --layout "$lay" --look none --trace --name "q26/$tag" > "$r/isaac_$tag.log" 2>&1
  if [[ -s "$r/$tag.json" ]]; then echo "$(date -Is) DONE $tag"; else echo "$(date -Is) FAILED $tag"; fi
}
worker() {  # every GPU runs the whole list in the same order
  local gpu=$1 j
  for j in "${jobs[@]}"; do
    [[ -e "$r/PAUSE" ]] && { echo "PAUSE"; return; }
    IFS=: read -r lay seed rep <<< "$j"; run "$gpu" "$lay" "$seed" "$rep"
  done
}
worker 0 & a=$!
worker 1 & b=$!
wait "$a"; wait "$b"
echo "$(date -Is) ALL_RUNS_DONE"
