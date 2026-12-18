export PATH=$HOME/.local/bin:$PATH
R=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real
O=output/dev/safety_v17b5400
C=$O/safety_cfg_v17b5400.json
CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_safety.py --run $R --checkpoint model_5400.pt --phase observe --cfg $C --num_envs 256 --seed 12 --out $O/observe_s12.json > $O/observe_s12.log 2>&1
for f in table table_ws push camera slap; do
  CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_safety.py --run $R --checkpoint model_5400.pt --phase inject --fault $f --cfg $C --num_envs 256 --seed 13 --out $O/inject_$f.json > $O/inject_$f.log 2>&1
done
echo DONE > $O/done
