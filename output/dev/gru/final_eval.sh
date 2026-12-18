# GRU fine-tune vs v17b 5400: screen, then paired MuJoCo (L4/L0/clean/v17 world) + Isaac same session
export PATH=$HOME/.local/bin:$PATH
R17=logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real
F=logs/rsl_rl/g1_pick_place/2026-12-12_06-35-19_gru_ft_lr1e-5
O=output/dev/gru/final
mkdir -p $O
until [ -f $F/model_6199.pt ] && ! tmux has-session -t =pp_gru_ft 2>/dev/null; do sleep 60; done
for ck in 5800 6000 6199; do for s in 1 2; do
  CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_pusher.py --run $F --checkpoint model_$ck.pt --level 4 --num_envs 256 --seed $s --out $O/screen_it${ck}_s$s.json > $O/screen_it${ck}_s$s.log 2>&1
done; done
BEST=$(python3 -c "
import json
r={c: sum(json.load(open(f'$O/screen_it{c}_s{s}.json'))['success'] for s in (1,2))/2 for c in (5800,6000,6199)}
print(max(r,key=r.get))")
echo "best GRU checkpoint: $BEST" > $O/best.txt
for s in 1 2 3; do
  for P in v17b5400:$R17:model_5400.pt gru_$BEST:$F:model_$BEST.pt; do
    n=${P%%:*}; rest=${P#*:}; run=${rest%%:*}; ck=${rest#*:}
    for L in 4 0; do
      CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_pusher.py --run $run --checkpoint $ck --level $L --num_envs 128 --seed $s --out $O/${n}_L${L}_s$s.json > $O/${n}_L${L}_s$s.log 2>&1
    done
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_pusher.py --run $run --checkpoint $ck --level 4 --num_envs 128 --seed $s --clean --out $O/${n}_L4clean_s$s.json > $O/${n}_L4clean_s$s.log 2>&1
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_v17.py --run $run --checkpoint $ck --num_envs 128 --seed $s --out $O/${n}_v17world_s$s.json > $O/${n}_v17world_s$s.log 2>&1
  done
done
echo MUJOCO_DONE > $O/mujoco_done
CUDA_VISIBLE_DEVICES=1 uv run python scripts/export_policy.py --run $F --checkpoint model_$BEST.pt --out $F/export_$BEST > $O/export.log 2>&1
V11=logs/rsl_rl/g1_pick_place/2026-12-05_08-58-09_v11b/export/deploy_spec.json
for s in 0 1; do for N in "" "--noise"; do for P in v17b5400:$R17/export gru_$BEST:$F/export_$BEST; do
  n=${P%%:*}; e=${P#*:}; c=$([ -z "$N" ] && echo clean || echo noise)
  CUDA_VISIBLE_DEVICES=1 timeout 2400 scripts/isaac/run.sh scripts/isaac/run_policy.py --export $e --num_envs 64 --push_level 4 --self_collision --appearance_from $V11 --seed $s $N --name grufinal_${n}_push4_${c}_s$s > $O/isaac_${n}_${c}_s$s.log 2>&1
done; done; done
echo DONE > $O/done
