#!/usr/bin/env bash
# Step 30 Phase 2 (NOTES step30-p2): after Step 28A2 has finished and both GPUs are free, train V19a (GPU 0) and
# V19b (GPU 1) for 800 iterations each, resumed read-only from v17b model_5400.
set -u
cd "$HOME/Mohammad/pick_place"
until grep -q ALL_RUNS_DONE output/vla/q28a2/queue.log 2>/dev/null; do sleep 60; done
until [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; do sleep 60; done
echo "$(date -Is) START v19a/v19b"
R=(--agent.resume True --agent.load-run 2026-12-11_21-42-35_v17b_real --agent.load-checkpoint model_5400.pt
   --agent.max-iterations 800)
TASK=G1-Dex3-PickPlace-Cam-V19a scripts/train.sh v19a_topple_contact 0 "${R[@]}" > /dev/null 2>&1 &
sleep 90
TASK=G1-Dex3-PickPlace-Cam-V19b scripts/train.sh v19b_topple 1 "${R[@]}" > /dev/null 2>&1 &
wait
echo "$(date -Is) V19_DONE"
