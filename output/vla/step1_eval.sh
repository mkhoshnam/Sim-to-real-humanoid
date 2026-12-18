#!/bin/bash
cd ~/Mohammad/pick_place
export CUDA_VISIBLE_DEVICES=1
scripts/isaac/run.sh scripts/vla/isaac_vla_scene.py --export output/deploy/v17b5400 --num_envs 64 --seed 0 --video 4 --save_cam output/vla/step1_s0_cam.png --name vla_step1_clean_s0 > output/vla/step1_clean_s0.log 2>&1
echo DONE_clean_s0 $? >> output/vla/step1_eval.status
scripts/isaac/run.sh scripts/vla/isaac_vla_scene.py --export output/deploy/v17b5400 --num_envs 64 --seed 1 --noise --name vla_step1_noise_s1 > output/vla/step1_noise_s1.log 2>&1
echo DONE_noise_s1 $? >> output/vla/step1_eval.status
