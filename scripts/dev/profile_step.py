"""Profile env.step cost: full vs. no perception noise vs. no camera (physics only)."""

import sys
import time

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.observation_manager import ObservationTermCfg

from g1pp.tasks.pick_place.env_cfg import make_env_cfg

N = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
variant = sys.argv[1]
cfg = make_env_cfg(num_envs=N)
if variant == "nonoise":
  cfg.observations["actor"].terms["objects"].params["add_noise"] = False
if variant in ("nocam", "nocam_dt5"):
  cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != "head_cam")
  cfg.observations["actor"].terms["objects"] = ObservationTermCfg(func=lambda env: torch.zeros(env.num_envs, 10, device=env.device))
if variant == "nocam_dt5":
  cfg.sim.mujoco.timestep = 0.005
  cfg.decimation = 4
if variant.startswith("nocam_"):
  cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != "head_cam")
  cfg.observations["actor"].terms["objects"] = ObservationTermCfg(func=lambda env: torch.zeros(env.num_envs, 10, device=env.device))
if variant == "nocam_pyr":
  cfg.sim.mujoco.cone = "pyramidal"; cfg.sim.mujoco.impratio = 1.0
if variant == "nocam_small":
  cfg.sim.njmax = 300; cfg.sim.nconmax = 60
if variant == "nocam_iter":
  cfg.sim.mujoco.iterations = 4; cfg.sim.mujoco.ls_iterations = 8
if variant == "nocam_all":
  cfg.sim.njmax = 300; cfg.sim.nconmax = 60; cfg.sim.mujoco.cone = "pyramidal"; cfg.sim.mujoco.impratio = 1.0
if variant == "lowres":
  cfg.scene.sensors[0].width, cfg.scene.sensors[0].height = 96, 54
env = ManagerBasedRlEnv(cfg, device="cuda:0")
env.reset()
act = torch.zeros(N, 10, device=env.device)
for _ in range(5):
  env.step(act)
torch.cuda.synchronize()
t = time.time()
for _ in range(20):
  env.step(act)
torch.cuda.synchronize()
dt = (time.time() - t) / 20
print(f"{variant}: {dt * 1000:.1f} ms/step -> {N / dt:.0f} env-steps/s")
if variant == "full":
  # time pieces
  perc = env.observation_manager._group_obs_class_term_cfgs["actor"][0].func
  torch.cuda.synchronize(); t = time.time()
  for _ in range(20):
    perc(env)
  torch.cuda.synchronize(); print(f"  perception term alone: {(time.time() - t) / 20 * 1000:.1f} ms")
  torch.cuda.synchronize(); t = time.time()
  for _ in range(20):
    env.sim.sense()
  torch.cuda.synchronize(); print(f"  sim.sense (render) alone: {(time.time() - t) / 20 * 1000:.1f} ms")
