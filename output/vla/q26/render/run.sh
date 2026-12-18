cd ~/Mohammad/pick_place
r() { CUDA_VISIBLE_DEVICES=$1 PYTHONDONTWRITEBYTECODE=1 scripts/isaac/run.sh scripts/vla/q24/scene_look.py --export output/deploy/v17b5400 --num_envs 64 --seed 10400 --hand_rate_limit --noise --pair --challenge shape --matched_size --selection learned --layout edge --look none --trace --seconds 2 $3 --name q26/render/$2 > output/vla/q26/render/$2.log 2>&1; echo "done $2"; }
( r 0 det_g0_r0 --render_det; r 0 det_g0_r1 --render_det; r 0 def_g0_r0 ""; r 0 def_g0_r1 "" ) &
( r 1 det_g1_r0 --render_det; r 1 def_g1_r0 "" ) &
wait; echo RENDER_ALL_DONE
