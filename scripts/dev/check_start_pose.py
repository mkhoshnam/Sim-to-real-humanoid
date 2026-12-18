"""Check the v7 start poses: for blend a (0 = ready, 1 = arm hanging) report how often the right arm/hand starts
inside or touching the table (impossible on a real robot) and the hand position relative to the table edge.

  uv run python scripts/dev/check_start_pose.py [num_envs]
"""

import sys

import torch

from mjlab.envs import ManagerBasedRlEnv

from g1pp.tasks.pick_place.env_cfg import make_env_cfg
from g1pp.tasks.pick_place.mdp.events import task_state
from g1pp.tasks.pick_place.mdp.scene import TABLE_HALF

N = int(sys.argv[1]) if len(sys.argv) > 1 else 256
for a in (0.0, 0.1, 0.2, 0.5, 1.0, None):  # None = the training mix
  cfg = make_env_cfg(num_envs=N, play=True)
  cfg.events.pop("push", None)
  if a is not None:
    cfg.events["reset_arm_start"].params["a_fixed"] = a
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  env.reset()
  robot, org = env.scene["robot"], env.scene.env_origins
  st = task_state(env)
  tpos = env.sim.data.mocap_pos[:, 0] - org
  front = tpos[:, 0] - TABLE_HALF[0]
  top = st["table_h"] - org[:, 2]
  ids = [i for i, nm in enumerate(robot.body_names) if nm.startswith("right_") and ("wrist" in nm or "hand" in nm or "elbow" in nm)]
  p = robot.data.body_link_pos_w[:, ids] - org[:, None]
  inside = ((p[..., 0] > front[:, None] - 0.03) & (p[..., 2] < top[:, None] + 0.02)).any(1)
  # one control step holding the measured pose, then the arm-table contact sensor
  act = torch.zeros(N, env.action_manager.total_action_dim, device=env.device)
  env.step(act)
  touch = env.scene.sensors["arm_table"].data.found.reshape(N, -1).any(1)
  hand = robot.data.body_link_pos_w[:, robot.body_names.index("right_wrist_yaw_link")] - org
  print(f"a={a if a is None else round(a, 1)}  in/below-table-edge {inside.float().mean():.2f}  arm-table contact after 1 step {touch.float().mean():.2f}"
        f"  wrist x-front {float((hand[:, 0] - front).median()):+.3f} m  z-top {float((hand[:, 2] - top).median()):+.3f} m", flush=True)
  env.close()
  del env
