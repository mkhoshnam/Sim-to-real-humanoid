"""Which policy joint moves fastest, and when? (diagnoses joint speeds above the target slew limit)

  uv run python scripts/dev/speed_trace.py <run_dir> <checkpoint>
"""

import sys
from dataclasses import asdict

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from g1pp.tasks.pick_place.env_cfg import make_env_cfg
from g1pp.tasks.pick_place.mdp import quantities
from g1pp.tasks.pick_place.rl_cfg import ppo_runner_cfg

cfg = make_env_cfg(num_envs=128)
cfg.events.pop("push")
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)
runner = MjlabOnPolicyRunner(venv, asdict(ppo_runner_cfg()), device="cuda:0")
runner.load(f"{sys.argv[1]}/{sys.argv[2]}", load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
arm = env.action_manager.get_term("arm")
ids, names = arm._target_ids, arm.target_names
obs = venv.get_observations()
T = 300
qd_hist, cmd_rate, contact = [], [], []
prev_cmd = None
with torch.inference_mode():
  for t in range(T):
    obs, *_ = venv.step(policy(obs))
    qd_hist.append(env.scene["robot"].data.joint_vel[:, ids].abs())
    c = arm._processed_actions.clone()
    if prev_cmd is not None:
      cmd_rate.append(((c - prev_cmd) / env.step_dt).abs())
    prev_cmd = c
    q = quantities(env)
    contact.append(q.contact_fingers | q.contact_thumb | q.contact_palm)
qd = torch.stack(qd_hist)  # T, N, J
cr = torch.stack(cmd_rate)
ct = torch.stack(contact)
print(f"{'joint':28s} {'p50 |qd|':>8s} {'p95':>6s} {'p99':>6s} {'max':>6s} {'cmd max':>8s}")
for j, n in enumerate(names):
  x = qd[..., j].flatten()
  print(f"{n:28s} {x.median():8.2f} {x.quantile(0.95):6.2f} {x.quantile(0.99):6.2f} {x.max():6.2f} {cr[..., j].max():8.2f}")
peak = qd.amax(-1)  # T, N
tpk = peak.argmax(0)
print("time of per-env peak speed (s): median", float(tpk.float().median() * env.step_dt))
print("fraction of per-env peaks during hand-cube contact:",
      float(ct[tpk, torch.arange(qd.shape[1])].float().mean()))
print("fraction of all samples with any joint > 1.6 rad/s:", float((peak > 1.6).float().mean()))
