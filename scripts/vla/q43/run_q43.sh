#!/usr/bin/env bash
# Step 43 (NOTES step43): train V20a (GPU 0: new rewards) and V20b (GPU 1: new rewards + camera shape inputs) from
# copies of v17b model_5400, 800 iterations each. v17b itself is only read.
#   run_q43.sh [iterations=800] [name suffix]
set -u
cd "$HOME/Mohammad/pick_place"
IT=${1:-800}; SUF=${2:-}
R=(--agent.resume True --agent.load-checkpoint model_5400.pt --agent.max-iterations "$IT")
echo "$(date -Is) START v20a/v20b it=$IT"
TASK=G1-Dex3-PickPlace-Cam-V20a scripts/train.sh v20a_upright$SUF 0 "${R[@]}" \
  --agent.load-run 2026-12-11_21-42-35_v17b_real > /dev/null 2>&1 &
A=$!
sleep 90
TASK=G1-Dex3-PickPlace-Cam-V20b scripts/train.sh v20b_upright_shape$SUF 1 "${R[@]}" \
  --agent.load-run 2026-12-23_00-00-00_q43_grown_v17b > /dev/null 2>&1 &
B=$!
wait $A; echo "$(date -Is) V20a exit $?"
wait $B; echo "$(date -Is) V20b exit $?"
echo "$(date -Is) Q43_TRAIN_DONE"
