#!/usr/bin/env bash
# Needle reader retrained on finder-placed dials (step 57), on denver: pictures -> training -> "not sure" line on the
# development scenes -> one run on the held-out scenes. Usage: scripts/finder/needle_run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=$HOME/.local/bin:$PATH LP_NUM_THREADS=1
D=output/finder/needle
mkdir -p $D
echo "== pictures"
CUDA_VISIBLE_DEVICES= MUJOCO_GL=egl uv run python scripts/inspect/gauge_data.py --finder --first 100000 --scenes 14000 --workers 24 > $D/data.txt 2>&1
echo "== train"
CUDA_VISIBLE_DEVICES=0 uv run python scripts/inspect/gauge_train.py --epochs 40 --data $D --weights output/finder/needle.pt > $D/train.txt 2>&1
echo "== development scenes"
test -d output/inspect/render/mujoco/hdev || CUDA_VISIBLE_DEVICES= MUJOCO_GL=egl uv run python scripts/inspect/render_mujoco.py --split hdev --workers 12 > $D/render_hdev.txt 2>&1
CUDA_VISIBLE_DEVICES= uv run python scripts/inspect/eval_views.py --backend mujoco --split hdev --reader gauge_found --workers 16 > $D/eval_mujoco_hdev.txt 2>&1
CUDA_VISIBLE_DEVICES= uv run python scripts/inspect/gauge_threshold.py --found > $D/threshold.txt 2>&1
sha256sum src/g1pp/gauge_found.py output/finder/finder.pt output/finder/needle.pt > $D/frozen.sha256
echo "== held-out scenes (one run, frozen)"
for s in htest htest2; do
  for b in mujoco isaac; do
    CUDA_VISIBLE_DEVICES= uv run python scripts/inspect/eval_views.py --backend $b --split $s --reader gauge_found --workers 16 > $D/eval_${b}_$s.txt 2>&1
  done
done
sha256sum -c $D/frozen.sha256
rm -rf output/inspect/render/mujoco/hdev
echo "== done"
