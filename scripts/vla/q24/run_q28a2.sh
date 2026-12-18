#!/usr/bin/env bash
# Step 28A2: corrected controls after the Step 28A review. Same configuration as Step 28A (--timing q28), fresh seeds
# 10900-10907, 7 arms x 3 repeats = 168 runs into output/vla/q28a2/ (trace on repeat 0), every arm logs candidate boxes
# (--cand_meta). First, 4 Step 30 diagnostic runs (look_raise, Step 27 seeds 10700-10703, repeat 0, object orientations
# and body positions in the trace) into output/vla/q30/. Protocol: NOTES.md step28a2.
set -u
cd "$HOME/Mohammad/pick_place"
r=output/vla/q28a2
mkdir -p "$r" output/vla/q30
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU busy"; exit 1; }
PY=../isaaclab_ws/env_isaaclab/bin/python
declare -A ARGS=(
  [look_raise]="--look look --clear raise"
  [look_raise_abs]="--look look --clear raise --rule abs"
  [hold]="--look hold"
  [hold_rank]="--look hold --rule rank"
  [always]="--look always"
  [always_rank]="--look always --rule rank"
  [none]="--look none"
  [diag30]="--look look --clear raise --diag_quat --diag_bodies"
)
ORDER=(look_raise look_raise_abs hold hold_rank always always_rank none)
{
  echo "{"
  echo "\"date\": \"$(date -Is)\", \"host\": \"$(hostname)\","
  echo "\"gpus\": \"$(nvidia-smi -L | tr '\n' ';')\","
  echo "\"driver\": \"$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)\","
  echo "\"sha256\": {"
  for f in scripts/vla/q24/scene_look.py scripts/vla/q24/look.py scripts/vla/q24/look_t.py scripts/vla/q24/look_q27.py \
           scripts/vla/q24/look_q28.py output/vla/q28/hold_steps.json scripts/vla/q24/analyze_q28a2.py scripts/vla/q24/layout.py \
           scripts/vla/q22/identity.py scripts/vla/q22/vision.py output/vla/q22/shape.pt scripts/vla/q16/challenges.py \
           src/g1pp/perception.py src/g1pp/imu.py src/g1pp/runtime.py output/deploy/v17b5400/policy.onnx \
           output/deploy/v17b5400/deploy_spec.json; do
    echo "  \"$f\": \"$(sha256sum "$f" | cut -d' ' -f1)\","
  done
  echo "  \"_\": \"\"},"
  echo "\"versions\": \"$($PY -c 'import torch,numpy,sys;print("python",sys.version.split()[0],"torch",torch.__version__,"cuda",torch.version.cuda,"numpy",numpy.__version__)' 2>/dev/null)\","
  echo "\"arms\": {"
  for a in "${ORDER[@]}"; do echo "  \"$a\": \"${ARGS[$a]}\","; done
  echo "  \"_\": \"\"},"
  echo "\"command\": \"scripts/isaac/run.sh scripts/vla/q24/scene_look.py --export output/deploy/v17b5400 --num_envs 64 --seed SEED --hand_rate_limit --noise --pair --challenge shape --matched_size --size_rng --selection learned --layout edge --timing q28 --cand_meta ARM_ARGS [--trace on repeat 0] --name q28a2/TAG\""
  echo "}"
} > "$r/provenance.json"
j0=(diag30:10700:0 diag30:10702:0); j1=(diag30:10701:0 diag30:10703:0)
si=0
for seed in 10900 10901 10902 10903 10904 10905 10906 10907; do
  for rep in 0 1 2; do
    for arm in "${ORDER[@]}"; do
      if (( (rep + si) % 2 == 0 )); then j0+=("$arm:$seed:$rep"); else j1+=("$arm:$seed:$rep"); fi
    done
  done
  si=$((si+1))
done
run() {  # gpu arm seed rep
  local gpu=$1 arm=$2 seed=$3 rep=$4 tag=${2}_${3}_r${4}
  local tr=""; [[ $rep == 0 ]] && tr="--trace"
  local name="q28a2/$tag"; [[ $arm == diag30 ]] && name="q30/$tag"
  [[ -s "output/vla/$name.json" ]] && { echo "skip $tag"; return 0; }
  echo "$(date -Is) BEGIN g$gpu $tag"
  CUDA_VISIBLE_DEVICES=$gpu PYTHONDONTWRITEBYTECODE=1 scripts/isaac/run.sh scripts/vla/q24/scene_look.py \
    --export output/deploy/v17b5400 --num_envs 64 --seed "$seed" --hand_rate_limit --noise --pair --challenge shape \
    --matched_size --size_rng --selection learned --layout edge --timing q28 --cand_meta ${ARGS[$arm]} $tr --name "$name" \
    > "$r/isaac_$tag.log" 2>&1
  if [[ -s "output/vla/$name.json" ]]; then echo "$(date -Is) DONE $tag"; else echo "$(date -Is) FAILED $tag"; fi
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
