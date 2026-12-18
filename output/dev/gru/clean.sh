# is the GRU's Isaac clean gap about clean inputs? MuJoCo L4 with/without actor noise, GRU vs v17b; then Isaac for the fine-tune at 5600
export PATH=$HOME/.local/bin:$PATH
R17=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real
D=logs/rsl_rl/g1_pick_place/2026-12-12_04-52_gru_distill_v17b
F=logs/rsl_rl/g1_pick_place/2026-12-12_06-35-19_gru_ft_lr1e-5
O=output/dev/gru
for s in 1 2 3; do for P in v17b5400:$R17 gru_distilled:$D; do n=${P%%:*}; r=${P#*:}
  CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_pusher.py --run $r --checkpoint model_5400.pt --level 4 --num_envs 128 --seed $s --clean --out $O/${n}_L4clean_s$s.json > $O/${n}_L4clean_s$s.log 2>&1
done; done
CUDA_VISIBLE_DEVICES=1 uv run python scripts/export_policy.py --run $F --checkpoint model_5600.pt --out $F/export_5600 > $O/export_ft5600.log 2>&1
V11=logs/rsl_rl/g1_pick_place/2026-12-05_08-58-09_v11b/export/deploy_spec.json
for s in 0 1; do
  CUDA_VISIBLE_DEVICES=1 timeout 2400 scripts/isaac/run.sh scripts/isaac/run_policy.py --export $F/export_5600 --num_envs 64 --push_level 4 --self_collision --appearance_from $V11 --seed $s --name gru_ft5600_push4_clean_s$s > $O/isaac_ft5600_clean_s$s.log 2>&1
done
echo DONE > $O/clean_done
