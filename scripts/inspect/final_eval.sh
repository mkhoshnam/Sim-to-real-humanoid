#!/usr/bin/env bash
# Clean evaluation of goals A and C on scenes never used for development.
set -e
cd ~/Mohammad/pick_place
export PATH=$HOME/.local/bin:$PATH OMP_NUM_THREADS=2
D=$(ls -d logs/rsl_rl/g1_walk/*walk_a5)
sha256sum scripts/inspect/{approach,press,odometry,world}.py src/g1pp/gauge3.py $D/model_6098.pt > output/inspect/rounds/eval_frozen.sha256
bash scripts/inspect/rounds.sh $D eval_press 61000 8 6 --press --video 1 --video-dir output/video/button_press
bash scripts/inspect/rounds.sh $D eval_read 62000 8 6 --video 1 --video-dir output/video/inspection_round
sha256sum -c output/inspect/rounds/eval_frozen.sha256
