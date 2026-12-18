"""Stage 4 (memory): distil the MLP candidate into a GRU student with the same 63 actor inputs (DAgger: the student
acts, the teacher labels every step), then write a PPO checkpoint (student actor + the teacher run's critic) that
`scripts/train.sh` can resume with the GRU task.

  uv run python scripts/dev/distill_gru.py --teacher_run <run dir> --teacher_ckpt model_N.pt --iterations 300 \
         [--num_envs 4096] [--out logs/rsl_rl/g1_pick_place/<date>_gru_distill]

Inputs stay real-sensor only: student and teacher both read the actor observation group (the critic is not used for
distillation; its weights are only copied into the PPO checkpoint for the fine-tune).
"""

from __future__ import annotations

import argparse
import copy
import time
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from rsl_rl.runners import DistillationRunner

from g1pp.tasks.pick_place.env_cfg import make_env_cfg
from g1pp.tasks.pick_place.rl_cfg import ppo_runner_cfg, ppo_runner_cfg_gru

ap = argparse.ArgumentParser()
ap.add_argument("--teacher_run", required=True)
ap.add_argument("--teacher_ckpt", required=True)
ap.add_argument("--iterations", type=int, default=300)
ap.add_argument("--num_envs", type=int, default=4096)
ap.add_argument("--out", default=None)
ap.add_argument("--secure_grasp", type=float, default=0.0, help="world of the teacher (0 = v17 world, 1 = v18)")
a = ap.parse_args()
out = Path(a.out or f"logs/rsl_rl/g1_pick_place/{time.strftime('%Y-%m-%d_%H-%M-%S')}_gru_distill")
out.mkdir(parents=True, exist_ok=True)

cfg = make_env_cfg(num_envs=a.num_envs, body_safety=1.0, realism=True, secure_grasp=a.secure_grasp)
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)

mlp, gru = asdict(ppo_runner_cfg()), asdict(ppo_runner_cfg_gru())
teacher = {k: v for k, v in mlp["actor"].items() if not k.startswith("rnn_") and k != "cnn_cfg"}
student = {k: v for k, v in gru["actor"].items() if k != "cnn_cfg"}
dcfg = copy.deepcopy(mlp)
dcfg.pop("actor"), dcfg.pop("critic")
dcfg.update({
  "class_name": "DistillationRunner",
  "student": student,
  "teacher": teacher,
  "algorithm": {"class_name": "Distillation", "num_learning_epochs": 1, "gradient_length": 16, "learning_rate": 5e-4,
                "max_grad_norm": 1.0, "loss_type": "mse"},
  "obs_groups": {"student": ("actor",), "teacher": ("actor",)},
  "num_steps_per_env": 32,
  "save_interval": 100,
  "max_iterations": a.iterations,
})
runner = DistillationRunner(venv, dcfg, str(out), "cuda:0")
runner.load(str(Path(a.teacher_run) / a.teacher_ckpt))  # PPO checkpoint -> teacher only
runner.learn(num_learning_iterations=a.iterations, init_at_random_ep_len=True)
runner.save(str(out / f"distill_{a.iterations}.pt"))

# PPO checkpoint for the fine-tune: GRU actor = student, critic = the teacher run's critic, fresh optimizer
ppo = MjlabOnPolicyRunner(venv, asdict(ppo_runner_cfg_gru()), str(out), "cuda:0")
src = torch.load(Path(a.teacher_run) / a.teacher_ckpt, map_location="cuda:0", weights_only=False)
ppo.alg._raw_actor.load_state_dict(runner.alg._raw_student.state_dict())
ppo.alg._raw_critic.load_state_dict(src["critic_state_dict"])
ppo.current_learning_iteration = int(src.get("iter", 0))
ppo.save(str(out / f"model_{ppo.current_learning_iteration}.pt"))
print(f"wrote {out / f'model_{ppo.current_learning_iteration}.pt'} (GRU actor from distillation, critic from {a.teacher_run})")
