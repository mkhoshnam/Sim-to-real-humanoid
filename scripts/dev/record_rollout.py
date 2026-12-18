"""Record MuJoCo policy rollouts for an open-loop MuJoCo -> Isaac replay (divergence test).

Nominal physics (no startup DR, no pushes), no sensor noise, no command delay, so both engines can apply the exact
same PD-target sequence from the exact same initial state. Saves output/replay/mujoco_rollout.npz + .json (names).

  uv run python scripts/dev/record_rollout.py <run_dir> <checkpoint> [num_envs] [steps]
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from g1pp.tasks.pick_place.env_cfg import make_env_cfg
from g1pp.tasks.pick_place.rl_cfg import ppo_runner_cfg

ROOT = Path(__file__).resolve().parents[2]
run, ckpt = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 16
T = int(sys.argv[4]) if len(sys.argv) > 4 else 300

cfg = make_env_cfg(num_envs=N, play=True)
for k in [k for k, e in cfg.events.items() if e.mode in ("startup", "interval")]:
  cfg.events.pop(k)
cfg.observations["actor"].terms["objects"].params["add_noise"] = False
# deterministic camera timing so Isaac can be paired exactly (1 frame per step, 1-step latency)
cfg.observations["actor"].terms["objects"].params["frame_period"] = 1
cfg.observations["actor"].terms["objects"].params["latency_steps"] = (1, 1)
for a in cfg.scene.entities["robot"].articulation.actuators:
  a.delay_min_lag = a.delay_max_lag = 0
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)
runner = MjlabOnPolicyRunner(venv, asdict(ppo_runner_cfg()), device="cuda:0")
runner.load(f"{run}/{ckpt}", load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

robot, cube, plate, table = (env.scene[k] for k in ("robot", "cube", "plate", "table"))
org = env.scene.env_origins
wrist = robot.body_names.index("right_wrist_yaw_link")
obs = venv.get_observations()  # after the initial reset
sd = env.sim.data
mocap_pos = sd.mocap_pos[:, 0] - org
mocap_quat = sd.mocap_quat[:, 0]
init = {
  "root_pos": (robot.data.root_link_pos_w - org).cpu().numpy(),
  "root_quat": robot.data.root_link_quat_w.cpu().numpy(),
  "joint_pos": robot.data.joint_pos.cpu().numpy(),
  "table_pos": mocap_pos.cpu().numpy(), "table_quat": mocap_quat.cpu().numpy(),
  "cube_pos": (cube.data.root_link_pos_w - org).cpu().numpy(), "cube_quat": cube.data.root_link_quat_w.cpu().numpy(),
  "plate_pos": (plate.data.root_link_pos_w - org).cpu().numpy(), "plate_quat": plate.data.root_link_quat_w.cpu().numpy(),
}
tr = {k: [] for k in ("obs", "action", "target", "joint_pos", "root_pos", "root_quat", "wrist_pos", "wrist_quat", "cube_pos", "cube_quat")}
done_at = np.full(N, T, dtype=np.int64)
with torch.inference_mode():
  for t in range(T):
    act = policy(obs)
    tr["obs"].append(obs["actor"].cpu().numpy().copy() if isinstance(obs, dict) or hasattr(obs, "keys") else obs.cpu().numpy().copy())
    tr["action"].append(act.cpu().numpy().copy())
    obs, _, dones, _ = venv.step(act)
    d = robot.data
    tr["target"].append(d.joint_pos_target.cpu().numpy().copy())
    tr["joint_pos"].append(d.joint_pos.cpu().numpy().copy())
    tr["root_pos"].append((d.root_link_pos_w - org).cpu().numpy())
    tr["root_quat"].append(d.root_link_quat_w.cpu().numpy())
    tr["wrist_pos"].append((d.body_link_pos_w[:, wrist] - org).cpu().numpy())
    tr["wrist_quat"].append(d.body_link_quat_w[:, wrist].cpu().numpy())
    tr["cube_pos"].append((cube.data.root_link_pos_w - org).cpu().numpy())
    tr["cube_quat"].append(cube.data.root_link_quat_w.cpu().numpy())
    dn = dones.cpu().numpy().astype(bool)
    done_at = np.where(dn & (done_at == T), t, done_at)
out = ROOT / "output/replay"
out.mkdir(parents=True, exist_ok=True)
np.savez(out / "mujoco_rollout.npz", **{f"init_{k}": v for k, v in init.items()},
         **{k: np.stack(v, 1) for k, v in tr.items()}, done_at=done_at)
meta = {"joint_names": list(robot.joint_names), "physics_dt": cfg.sim.mujoco.timestep, "decimation": cfg.decimation,
        "num_envs": N, "steps": T, "checkpoint": f"{run}/{ckpt}",
        "note": "positions env-local; quats wxyz; target = PD target applied during step t (physical, no bias)"}
(out / "mujoco_rollout.json").write_text(json.dumps(meta, indent=1))
print("saved", out / "mujoco_rollout.npz", "episodes ended early:", int((done_at < T).sum()))
