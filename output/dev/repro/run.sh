export PATH=$HOME/.local/bin:$PATH
R15=logs/rsl_rl/g1_pick_place/2026-12-11_14-03-05_v15_bodysafe
R13=logs/rsl_rl/g1_pick_place/2026-12-05_18-37-18_v13
for s in 1 2 3; do for L in 4 0; do
  CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_pusher.py --run $R15 --checkpoint model_4799.pt --level $L --num_envs 128 --seed $s --out output/dev/repro/v15_L${L}_s$s.json > output/dev/repro/v15_L${L}_s$s.log 2>&1
done; done
for s in 1 2 3; do
  CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_pusher.py --run $R13 --checkpoint model_4400.pt --level 4 --num_envs 128 --seed $s --out output/dev/repro/v13_4400_L4_s$s.json > output/dev/repro/v13_4400_L4_s$s.log 2>&1
done
echo DONE > output/dev/repro/done
E=logs/rsl_rl/g1_pick_place/2026-12-11_14-03-05_v15_bodysafe/export
for s in 0 1; do
  CUDA_VISIBLE_DEVICES=1 timeout 1800 scripts/isaac/run.sh scripts/isaac/run_policy.py --export $E --num_envs 64 --push_level 4 --self_collision --appearance_from logs/rsl_rl/g1_pick_place/2026-12-05_08-58-09_v11b/export/deploy_spec.json --seed $s --name repro_v15_push4_clean_v11bcol_selfcol_s$s > output/dev/repro/isaac_v15_s$s.log 2>&1
done
echo DONE2 > output/dev/repro/done2
R15=logs/rsl_rl/g1_pick_place/2026-12-11_14-03-05_v15_bodysafe
for s in 1 2 3; do
  CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_v17.py --run $R15 --checkpoint model_4799.pt --num_envs 128 --seed $s --out output/dev/v17/v15_newslip_s$s.json > output/dev/v17/v15_newslip_s$s.log 2>&1
done
CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_v17.py --run $R15 --checkpoint model_4799.pt --num_envs 256 --seed 4 --slip_p 1.0 --out output/dev/v17/v15_newslip_all_s4.json > output/dev/v17/v15_newslip_all_s4.log 2>&1
echo DONE3 > output/dev/repro/done3
