set -u
cd ~/Mohammad/pick_place
C="scripts/isaac/run.sh scripts/vla/q24/scene_look.py --export output/deploy/v17b5400 --num_envs 64 --hand_rate_limit --pair --challenge shape --selection learned --noise --matched_size"
(CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 $C --seed 10200 --seconds 1.5 --name q25/dev/repro_10200 > output/vla/q25/dev/isaac_repro.log 2>&1; echo repro $?) &
(CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 $C --seed 10490 --look look --save_look output/vla/q25/dev/look_10490.png --video 6 --name q25/dev/edge_look_10490 > output/vla/q25/dev/isaac_look.log 2>&1; echo look $?) &
wait
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 $C --seed 10490 --layout fixed --save_cam output/vla/q25/dev/fixed_10490.png --name q25/dev/fixed_none_10490 > output/vla/q25/dev/isaac_fixed.log 2>&1; echo fixed $?
echo DEV_DONE
