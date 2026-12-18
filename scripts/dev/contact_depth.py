"""How deep do the hand / arm press into the table and cube in MuJoCo during policy rollouts? (soft-contact
exploitation check; PhysX contacts are near-rigid). Replays env states on CPU MuJoCo to read contacts.

  uv run python scripts/dev/contact_depth.py <run_dir> <checkpoint>
"""

import sys
from dataclasses import asdict

import mujoco
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from g1pp.tasks.pick_place.env_cfg import make_env_cfg
from g1pp.tasks.pick_place.mdp import quantities
from g1pp.tasks.pick_place.rl_cfg import ppo_runner_cfg

cfg = make_env_cfg(num_envs=32)
cfg.events.pop("push")
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)
runner = MjlabOnPolicyRunner(venv, asdict(ppo_runner_cfg()), device="cuda:0")
runner.load(f"{sys.argv[1]}/{sys.argv[2]}", load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
m = env.sim.mj_model
d = mujoco.MjData(m)
table = m.geom("table/table_top").id
cube = m.geom("cube/cube_geom").id
hand = {i for i in range(m.ngeom) if m.geom(i).name.startswith("robot/right_hand") or "right_wrist" in m.geom(i).name}
arm = {i for i in range(m.ngeom) if "right_" in m.geom(i).name and "collision" in m.geom(i).name} - hand
E = 16
pen = {"hand_table": [], "arm_table": [], "hand_cube": []}
grasp_h = []
obs = venv.get_observations()
with torch.inference_mode():
  for t in range(250):
    obs, *_ = venv.step(policy(obs))
    q = quantities(env)
    sd = env.sim.data
    for e in range(E):
      d.qpos[:] = sd.qpos[e].cpu().numpy()
      d.mocap_pos[:] = sd.mocap_pos[e].cpu().numpy()
      d.mocap_quat[:] = sd.mocap_quat[e].cpu().numpy()
      mujoco.mj_forward(m, d)
      for c in d.contact[: d.ncon]:
        g = {c.geom1, c.geom2}
        if table in g and g & hand:
          pen["hand_table"].append(-c.dist)
        elif table in g and g & arm:
          pen["arm_table"].append(-c.dist)
        elif cube in g and g & hand:
          pen["hand_cube"].append(-c.dist)
      if bool(q.grasped[e]):
        grasp_h.append(float(q.grasp_w[e, 2] - (q.rest_z[e] - q.cube_half[e])))
for k, v in pen.items():
  v = np.array(v) * 1000
  if len(v):
    print(f"{k:11s}: contacts {len(v):6d}  penetration mm: mean {v.mean():5.2f}  p95 {np.percentile(v, 95):5.2f}  max {v.max():5.2f}")
  else:
    print(f"{k:11s}: no contacts")
gh = np.array(grasp_h) * 100
print(f"grasp-site height above table while grasped: median {np.median(gh):.2f} cm, p5 {np.percentile(gh, 5):.2f} cm")
