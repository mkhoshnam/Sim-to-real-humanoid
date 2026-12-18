"""Is the cube / plate visible to the head camera at the ready pose, over the spawn layout? (no noise)

  uv run python scripts/dev/check_visibility.py [wide]
"""

import sys

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse

from g1pp.tasks.pick_place.env_cfg import WIDE_LAYOUT, make_env_cfg

cfg = make_env_cfg(num_envs=2048)
cfg.events.pop("push")
cfg.observations["actor"].terms["objects"].params["add_noise"] = False
if len(sys.argv) > 1 and sys.argv[1] == "wide":
  cfg.events["reset_layout"].params = dict(WIDE_LAYOUT)
env = ManagerBasedRlEnv(cfg, device="cuda:0")
env.reset()
perc = env.observation_manager._group_obs_class_term_cfgs["actor"][0].func
act = torch.zeros(env.num_envs, 10, device=env.device)
act[:, -1] = -1
for _ in range(10):
  env.step(act)
robot = env.scene["robot"]
estimates, _ = perc._raw_estimates()
(cp, cv), (pp, pv) = estimates
for name, ent, valid in (("cube", "cube", cv), ("plate", "plate", pv)):
  p = quat_apply_inverse(robot.data.root_link_quat_w, env.scene[ent].data.root_link_pos_w - robot.data.root_link_pos_w)
  print(f"{name}: visible {valid.float().mean():.3f}")
  for lo, hi in ((-0.5, -0.30), (-0.30, -0.15), (-0.15, 0.0), (0.0, 0.15)):
    for xlo, xhi in ((0.2, 0.33), (0.33, 0.5)):
      m = (p[:, 1] >= lo) & (p[:, 1] < hi) & (p[:, 0] >= xlo) & (p[:, 0] < xhi)
      if m.sum() > 10:
        print(f"   y[{lo:+.2f},{hi:+.2f}) x[{xlo:.2f},{xhi:.2f}): n={int(m.sum()):4d} visible {valid[m].float().mean():.2f}")
