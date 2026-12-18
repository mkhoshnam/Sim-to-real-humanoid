"""Equivalence check: the robot-side runtime (g1pp.runtime) reproduces the training environment step by step.

The runtime gets only what the robot has (encoder q/dq incl. encoder bias, raw IMU gyro/accelerometer, the 13 camera
features) and drives the MuJoCo env with its own actions. Compared every step, for envs that have not reset yet:
  - its 63 observations vs the env's actor observations (sensor noise off, so both must agree)
  - its arm targets vs the env's rate-limited arm command, its hand targets vs the env's grasp targets.

  uv run python scripts/dev/check_runtime.py --export <run>/export [--num_envs 16] [--steps 300]
"""

from __future__ import annotations

import argparse
import json

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from g1pp.runtime import PolicyRuntime
from g1pp.tasks.pick_place.env_cfg import make_env_cfg

ap = argparse.ArgumentParser()
ap.add_argument("--export", required=True)
ap.add_argument("--num_envs", type=int, default=16)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--realism", action="store_true")
a = ap.parse_args()
torch.manual_seed(a.seed)

cfg = make_env_cfg(num_envs=a.num_envs, body_safety=1.0, realism=a.realism)
cfg.seed = a.seed
cfg.observations["actor"].enable_corruption = False
for t in ("objects", "imu"):
  cfg.observations["actor"].terms[t].params["add_noise"] = False
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)
robot = env.scene["robot"]
arm, grasp = env.action_manager.get_term("arm"), env.action_manager.get_term("grasp")
imu = dict(zip(env.observation_manager._group_obs_term_names["actor"],
               env.observation_manager._group_obs_term_cfgs["actor"]))["imu"].func

rt = PolicyRuntime(a.export, batch=a.num_envs, speed_scale=arm._speed[:, 0].clone(), device="cuda:0")
assert list(arm._target_names) == rt.arm_names, (arm._target_names, rt.arm_names)
rt.g_step = grasp._max_step.clone()  # training randomises the hand closing speed per episode (deploy: nominal)
assert [robot.joint_names[i] for i in grasp._ids.tolist()] == rt.grasp_names
perm = torch.tensor([list(robot.joint_names).index(n) for n in rt.joint_names], device="cuda:0")


def measured():
  d = robot.data
  q = (d.joint_pos + d.encoder_bias)[:, perm]
  dq = d.joint_vel[:, perm]
  sd = env.sim.data.sensordata
  return q, dq, sd[:, imu.g_sl], sd[:, imu.a_sl]


obs = venv.get_observations()["actor"] if hasattr(venv.get_observations(), "keys") else venv.get_observations()
live = torch.ones(a.num_envs, dtype=torch.bool, device="cuda:0")
err = {"joint_pos": 0.0, "joint_vel": 0.0, "imu": 0.0, "last_action": 0.0, "arm_cmd": 0.0, "hand": 0.0}
sl = {"joint_pos": slice(0, 17), "joint_vel": slice(17, 34), "imu": slice(34, 40), "last_action": slice(40, 50)}
n_cmp = 0
for t in range(a.steps):
  q, dq, gyro, acc = measured()
  out = rt.step(q, dq, gyro, acc, obs[:, 50:63])
  if live.any():
    for k, s in sl.items():
      err[k] = max(err[k], float((out.obs[live, s] - obs[live, s]).abs().max()))
  o, _, dones, _ = venv.step(out.action)
  obs = o["actor"] if hasattr(o, "keys") else o
  live &= ~dones.bool()
  if live.any():
    err["arm_cmd"] = max(err["arm_cmd"], float((arm._cmd[live] - out.arm_cmd[live]).abs().max()))
    err["hand"] = max(err["hand"], float((grasp._target[live] - out.hand[live]).abs().max()))
    n_cmp += int(live.sum())
res = {"export": a.export, "recurrent": rt.policy.recurrent, "env_steps_compared": n_cmp,
       "live_envs_at_end": int(live.sum()), "max_abs_err": err,
       "ok": all(v < 1e-4 for v in err.values()) and n_cmp > 0}
print("RESULT", json.dumps(res))
