export PATH=$HOME/.local/bin:$PATH
R=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real
O=output/dev/safety_v17b5400
CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_safety.py --run $R --checkpoint model_5400.pt --phase calib --num_envs 256 --seed 11 --write_cfg $O/safety_cfg_v17b5400_raw.json --out $O/calib.json > $O/calib.log 2>&1
echo CALIB_DONE > $O/calib_done
