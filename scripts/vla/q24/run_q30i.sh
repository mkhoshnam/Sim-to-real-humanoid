#!/usr/bin/env bash
# Step 30 Phase 4: Isaac comparison of the V19c candidate against frozen v17b (protocol: NOTES.md step30-p4).
# Same configuration as Step 28A2 (timing q28, edge layout, --noise, learned selection, --cand_meta), fresh seeds
# 11000-11007, 3 repeats. Arms = policy x look rule:
#   v17b_lr / v19c_lr   look_raise, legacy rule (registered primary comparison)
#   v17b_lra / v19c_lra look_raise_abs (matched check under the current reference controller)
# Repeat 0 records traces with object orientations and bodies (--trace --diag_quat --diag_bodies; logging only).
# Then a MuJoCo static-object check (pusher L0, seeds 4-9, 128 envs) for v17b and V19c. 96 + 12 jobs, into
# output/vla/q30i/. No promotion, no further runs.
set -u
cd "$HOME/Mohammad/pick_place"
r=output/vla/q30i
mkdir -p "$r" "$r/l0"
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU busy"; exit 1; }
PY=../isaaclab_ws/env_isaaclab/bin/python
declare -A EXP=([v17b]=output/deploy/v17b5400 [v19c]=output/deploy/v19c6199)
declare -A RUN=([v17b]=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real/model_5400.pt
                [v19c]=logs/rsl_rl/g1_pick_place/2026-12-16_18-44-33_v19c_topple35/model_6199.pt)
declare -A RULE=([lr]="--look look --clear raise --rule legacy" [lra]="--look look --clear raise --rule abs")
ORDER=(v17b_lr v19c_lr v17b_lra v19c_lra)
{
  echo "{"
  echo "\"date\": \"$(date -Is)\", \"host\": \"$(hostname)\","
  echo "\"gpus\": \"$(nvidia-smi -L | tr '\n' ';')\","
  echo "\"driver\": \"$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)\","
  echo "\"sha256\": {"
  for f in scripts/vla/q24/scene_look.py scripts/vla/q24/look.py scripts/vla/q24/look_t.py scripts/vla/q24/look_q27.py \
           scripts/vla/q24/look_q28.py output/vla/q28/hold_steps.json scripts/vla/q24/analyze_q30i.py scripts/vla/q24/layout.py \
           scripts/vla/q22/identity.py scripts/vla/q22/vision.py output/vla/q22/shape.pt scripts/vla/q16/challenges.py \
           src/g1pp/perception.py src/g1pp/imu.py src/g1pp/runtime.py scripts/dev/check_pusher.py \
           output/deploy/v17b5400/policy.onnx output/deploy/v17b5400/deploy_spec.json \
           output/deploy/v19c6199/policy.onnx output/deploy/v19c6199/deploy_spec.json "${RUN[v17b]}" "${RUN[v19c]}"; do
    echo "  \"$f\": \"$(sha256sum "$f" | cut -d' ' -f1)\","
  done
  echo "  \"_\": \"\"},"
  echo "\"arms\": {"
  for a in "${ORDER[@]}"; do echo "  \"$a\": \"--export ${EXP[${a%_*}]} ${RULE[${a#*_}]}\","; done
  echo "  \"_\": \"\"},"
  echo "\"command\": \"scripts/isaac/run.sh scripts/vla/q24/scene_look.py --export EXPORT --num_envs 64 --seed SEED --hand_rate_limit --noise --pair --challenge shape --matched_size --size_rng --selection learned --layout edge --timing q28 --cand_meta RULE_ARGS [--trace --diag_quat --diag_bodies on repeat 0] --name q30i/TAG\","
  echo "\"mujoco\": \"scripts/dev/check_pusher.py --run RUN --checkpoint CKPT --seed 4..9 --num_envs 128 --level 0 --out q30i/l0/POLICY_sSEED.json\""
  echo "}"
} > "$r/provenance.json"
# GPU balance: a (seed, repeat) cell keeps all four arms on one GPU, alternating by seed and repeat; within a cell the
# arm order rotates with the seed so neither policy always runs first.
j0=(); j1=()
si=0
for seed in 11000 11001 11002 11003 11004 11005 11006 11007; do
  for rep in 0 1 2; do
    for k in 0 1 2 3; do
      arm=${ORDER[$(( (k + si) % 4 ))]}
      if (( (rep + si) % 2 == 0 )); then j0+=("$arm:$seed:$rep"); else j1+=("$arm:$seed:$rep"); fi
    done
  done
  si=$((si+1))
done
for s in 4 5 6; do for p in v17b v19c; do j0+=("L0_$p:$s:0"); done; done
for s in 7 8 9; do for p in v19c v17b; do j1+=("L0_$p:$s:0"); done; done
run() {  # gpu arm seed rep
  local gpu=$1 arm=$2 seed=$3 rep=$4
  if [[ $arm == L0_* ]]; then
    local p=${arm#L0_} out="$r/l0/${arm#L0_}_s$seed.json"
    [[ -s "$out" ]] && { echo "skip $arm $seed"; return 0; }
    echo "$(date -Is) BEGIN g$gpu L0 $p s$seed"
    CUDA_VISIBLE_DEVICES=$gpu PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B scripts/dev/check_pusher.py \
      --run "$(dirname "${RUN[$p]}")" --checkpoint "$(basename "${RUN[$p]}")" --seed "$seed" --num_envs 128 --level 0 \
      --out "$out.pending" > "$r/l0/${p}_s$seed.log" 2>&1 && mv "$out.pending" "$out"
    if [[ -s "$out" ]]; then echo "$(date -Is) DONE L0 $p s$seed"; else echo "$(date -Is) FAILED L0 $p s$seed"; fi
    return 0
  fi
  local tag=${arm}_${seed}_r${rep} pol=${arm%_*} rule=${arm#*_}
  local tr=""; [[ $rep == 0 ]] && tr="--trace --diag_quat --diag_bodies"
  [[ -s "output/vla/q30i/$tag.json" ]] && { echo "skip $tag"; return 0; }
  echo "$(date -Is) BEGIN g$gpu $tag"
  CUDA_VISIBLE_DEVICES=$gpu PYTHONDONTWRITEBYTECODE=1 scripts/isaac/run.sh scripts/vla/q24/scene_look.py \
    --export "${EXP[$pol]}" --num_envs 64 --seed "$seed" --hand_rate_limit --noise --pair --challenge shape \
    --matched_size --size_rng --selection learned --layout edge --timing q28 --cand_meta ${RULE[$rule]} $tr \
    --name "q30i/$tag" > "$r/isaac_$tag.log" 2>&1
  if [[ -s "output/vla/q30i/$tag.json" ]]; then echo "$(date -Is) DONE $tag"; else echo "$(date -Is) FAILED $tag"; fi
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
$PY -B scripts/vla/q24/analyze_q30i.py > "$r/analyze.log" 2>&1 && echo "$(date -Is) REPORT_DONE" || echo "$(date -Is) ANALYSIS_FAILED"
