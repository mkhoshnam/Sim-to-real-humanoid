export PATH=$HOME/.local/bin:$PATH
cd ~/Mohammad/pick_place
V17=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real; V19=logs/rsl_rl/g1_pick_place/2026-12-16_18-44-33_v19c_topple35
job() { CUDA_VISIBLE_DEVICES=$1 uv run python -B scripts/dev/post_place_mj.py --run $2 --checkpoint $3 --num_envs 256 --seed $4 --out output/dev/q31a/$5_s$4.json > output/dev/q31a/$5_s$4.log 2>&1 && echo "$(date -Is) DONE $5 s$4" || echo "$(date -Is) FAILED $5 s$4"; }
( for s in 1 2 3 4; do job 0 $V17 model_5400.pt $s v17b; done ) &
( for s in 1 2 3 4; do job 1 $V19 model_6199.pt $s v19c; done ) &
wait; echo "$(date -Is) ALL_DONE"
