"""Signed perception bias (estimate - truth, pelvis frame, cm) at the ready pose in MuJoCo, no noise, nominal camera."""

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse

from g1pp.tasks.pick_place.env_cfg import make_env_cfg

cfg = make_env_cfg(num_envs=512)
for k in ("push", "cam_pos", "cam_quat", "cam_fovy"):
  cfg.events.pop(k)
cfg.observations["actor"].terms["objects"].params["add_noise"] = False
env = ManagerBasedRlEnv(cfg, device="cuda:0")
env.reset()
perc = env.observation_manager._group_obs_class_term_cfgs["actor"][0].func
act = torch.zeros(env.num_envs, 10, device=env.device)
act[:, -1] = -1
for _ in range(3):
  env.step(act)
estimates, _ = perc._raw_estimates()
cp, cv = estimates[0]
rb = env.scene["robot"].data
cube_b = quat_apply_inverse(rb.root_link_quat_w, env.scene["cube"].data.root_link_pos_w - rb.root_link_pos_w)
v = (cp - cube_b)[cv] * 100
print("MuJoCo signed bias cm (x,y,z):", v.mean(0).tolist(), " |err| mean cm", float(v.norm(dim=-1).mean()))
