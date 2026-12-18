# stage 4: after the distillation, (a) quick eval of the distilled GRU, (b) PPO fine-tune it (copy; v17b untouched)
export PATH=$HOME/.local/bin:$PATH
D=logs/rsl_rl/g1_pick_place/2026-12-12_04-52_gru_distill_v17b
O=output/dev/gru
until [ -f $D/model_5400.pt ] && ! tmux has-session -t =pp_gru 2>/dev/null; do sleep 60; done
tmux new-session -d -s pp_gru_ft "TASK=G1-Dex3-PickPlace-Cam-V17-GRU scripts/train.sh gru_ft_v17b 1 --agent.resume True --agent.load-run $(basename $D) --agent.load-checkpoint model_5400.pt --agent.max-iterations 800 --agent.algorithm.entropy-coef 0.0"
for s in 1 2 3; do
  CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_pusher.py --run $D --checkpoint model_5400.pt --level 4 --num_envs 128 --seed $s --out $O/distilled_L4_s$s.json > $O/distilled_L4_s$s.log 2>&1
done
echo DONE > $O/distilled_done
