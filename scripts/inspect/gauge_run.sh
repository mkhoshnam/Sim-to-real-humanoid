#!/usr/bin/env bash
# The learned gauge reader end to end (denver): data -> train -> threshold on development scenes -> held-out scenes.
# Usage: scripts/inspect/gauge_run.sh   (stops the data job pp_gauge once enough pictures exist)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=$HOME/.local/bin:$PATH
D=output/inspect/gauge_net
while [ ! -f $D/data_100000_07.npz ] && tmux has-session -t pp_gauge 2>/dev/null; do sleep 30; done
sleep 20
tmux kill-session -t pp_gauge 2>/dev/null || true
pkill -u "$USER" -f "scripts/inspect/gauge_data.py" || true
rm -rf /tmp/than_g1[0-9][0-9][0-9][0-9][0-9]_*
echo "== train"
CUDA_VISIBLE_DEVICES=1 uv run python scripts/inspect/gauge_train.py --epochs 40
echo "== development scenes (MuJoCo pictures, re-rendered; the old ones were deleted)"
CUDA_VISIBLE_DEVICES= uv run python scripts/inspect/render_mujoco.py --split hdev --workers 16 > $D/render_hdev.txt 2>&1
CUDA_VISIBLE_DEVICES= uv run python scripts/inspect/eval_views.py --backend mujoco --split hdev --reader gauge_net --workers 16 > $D/eval_mujoco_hdev.txt 2>&1
CUDA_VISIBLE_DEVICES= uv run python scripts/inspect/gauge_threshold.py
sha256sum src/g1pp/gauge_net.py $D/net.pt > $D/frozen.sha256
echo "== held-out scenes (one run, frozen)"
for s in htest htest2; do
  for b in mujoco isaac; do
    CUDA_VISIBLE_DEVICES= uv run python scripts/inspect/eval_views.py --backend $b --split $s --reader gauge_net --workers 16 > $D/eval_${b}_$s.txt 2>&1
  done
done
sha256sum -c $D/frozen.sha256
rm -rf output/inspect/render/mujoco/hdev
echo "== done"
