"""How often the robot's own colour segmentation finds the cube in MuJoCo, and what that costs (diagnostic).

Same quantities as the Isaac evaluator's `cube_visibility`: cube seen in the first camera frame, fraction of frames
with a valid cube detection, success split by seen / not seen at start. Optional cube colour ranges (scene DR) to
compare with Isaac's paler rendering.

  uv run python scripts/dev/check_detection.py --run <run> --checkpoint model_N.pt [--num_envs 128]
         [--cube_sat 0.55 0.95] [--cube_val 0.55 0.95]
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from g1pp.tasks.pick_place.env_cfg import make_env_cfg
from g1pp.tasks.pick_place.mdp import quantities
from g1pp.tasks.pick_place.rl_cfg import ppo_runner_cfg

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--num_envs", type=int, default=128)
ap.add_argument("--cube_sat", type=float, nargs=2, default=None)
ap.add_argument("--cube_val", type=float, nargs=2, default=None)
a = ap.parse_args()

cfg = make_env_cfg(num_envs=a.num_envs)
cfg.events.pop("push")
if a.cube_sat:
  cfg.events["color_cube"].params["sat"] = tuple(a.cube_sat)
if a.cube_val:
  cfg.events["color_cube"].params["val"] = tuple(a.cube_val)
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)
runner = MjlabOnPolicyRunner(venv, asdict(ppo_runner_cfg()), device="cuda:0")
runner.load(str(Path(a.run) / a.checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
om = env.observation_manager
perc = dict(zip(om._group_obs_term_names["actor"], om._group_obs_term_cfgs["actor"]))["objects"].func

N, T = env.num_envs, int(env.max_episode_length)
obs = venv.get_observations()
alive = torch.ones(N, dtype=torch.bool, device=env.device)
succ = torch.zeros(N, dtype=torch.bool, device=env.device)
seen0 = None
n_seen = torch.zeros(N, device=env.device)
n_frames = 0
last = None
for t in range(T - 1):
  with torch.no_grad():
    obs, _, dones, _ = venv.step(policy(obs))
  v = perc.debug.get("cube_raw_valid")
  if v is not None and v is not last:  # a new camera frame was processed
    last = v
    if seen0 is None:
      seen0 = v.clone()
    n_seen += v.float() * alive.float()
    n_frames += 1
  succ |= alive & quantities(env).success
  alive &= ~dones.bool()
print(f"cube sat {cfg.events['color_cube'].params['sat']} val {cfg.events['color_cube'].params['val']}: "
      f"seen at start {float(seen0.float().mean()):.3f}, frames with cube {float((n_seen / n_frames).mean()):.3f}, "
      f"success {float(succ.float().mean()):.3f} (if seen at start {float(succ[seen0].float().mean()):.3f}, "
      f"if not {float(succ[~seen0].float().mean()) if (~seen0).any() else float('nan'):.3f}, n={int((~seen0).sum())})")
