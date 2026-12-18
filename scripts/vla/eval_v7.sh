#!/usr/bin/env bash
# Called once after the v7 export. Existing v5 Step 12 JSONs are read only.
set -eo pipefail
cd "$HOME/Mohammad/pick_place"
V=$HOME/Mohammad/vla
R=output/vla
export NENV=64
test -s "$V/runs/v7/model.safetensors.index.json"
grep -Eq '"g1_prefix_rtc": *true' "$V/runs/v7/config.json"
for port in 5617 5618; do
  if tmux has-session -t "=pp_vla_bridge$port" 2>/dev/null; then echo "Busy bridge $port"; exit 1; fi
done
if compgen -G "$R/s13_*_s*.json" >/dev/null; then echo "Existing Step 13 results, refusing overwrite"; exit 1; fi
base="--exec_h 8 --hand_rate_limit"
delay="$base --vla_delay_s 0.32 --vla_delay_jitter_s 0.08"
for s in 8000 8001 8002; do
  echo "s13_v7prefix_s$s|--seed $s $delay --vla_rtc 0 3"
done > "$R/s13_a.txt"
for s in 8000 8001 8002; do
  echo "s13_v7sync_s$s|--seed $s $base"
done >> "$R/s13_a.txt"
for s in 8000 8001 8002; do
  echo "s13_v7async_s$s|--seed $s $delay"
done > "$R/s13_b.txt"
for s in 8000 8001 8002; do
  echo "s13_v5prefix_s$s|--seed $s $delay --vla_rtc 0 3"
done > "$R/s13_c.txt"
run_batch() {
  local gpu=$1 port=$2 model=$3 list=$4
  echo "$(date -Is) starting $model $list"
  bash "$R/vla_runs.sh" "$gpu" "$port" "$V/runs/$model" "$R/s13_$list.txt" | tee "$R/s13_$list.log" || return 1
  if grep -q FAILED "$R/s13_$list.log"; then return 1; fi
}
echo "$(date -Is) EVAL"
run_batch 0 5617 v7 a &
a=$!
( run_batch 1 5618 v7 b && run_batch 1 5618 v5 c ) &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
if (( rc )); then echo "FAILED Step 13 evaluation. Inspect s13_*.log"; exit 1; fi
.venv/bin/python scripts/vla/report_v7.py --write
echo "$(date -Is) REPORT_DONE"
