export PATH=$HOME/.local/bin:$PATH
R15=logs/rsl_rl/g1_pick_place/2026-12-11_14-03-05_v15_bodysafe
R17=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real
O=output/dev/step12
for s in 1 2 3; do for L in 4 0; do
  for P in v15:$R15:model_4799.pt v17b5400:$R17:model_5400.pt; do
    n=${P%%:*}; rest=${P#*:}; run=${rest%%:*}; ck=${rest#*:}
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_pusher.py --run $run --checkpoint $ck --level $L --num_envs 128 --seed $s --out $O/${n}_L${L}_s$s.json > $O/${n}_L${L}_s$s.log 2>&1
  done
done; done
for s in 1 2 3; do
  CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_v17.py --run $R17 --checkpoint model_5400.pt --num_envs 128 --seed $s --out $O/v17b5400_v17world_s$s.json > $O/v17b5400_v17world_s$s.log 2>&1
done
echo MUJOCO_DONE > $O/mujoco_done
V11=logs/rsl_rl/g1_pick_place/2026-12-05_08-58-09_v11b/export/deploy_spec.json
for s in 0 1; do for N in "" "--noise"; do for P in v15:$R15/export v17b5400:$R17/export; do
  n=${P%%:*}; e=${P#*:}; c=$([ -z "$N" ] && echo clean || echo noise)
  CUDA_VISIBLE_DEVICES=1 timeout 1800 scripts/isaac/run.sh scripts/isaac/run_policy.py --export $e --num_envs 64 --push_level 4 --self_collision --appearance_from $V11 --seed $s $N --name step12_${n}_push4_${c}_s$s > $O/isaac_${n}_${c}_s$s.log 2>&1
done; done; done
echo DONE > $O/done
