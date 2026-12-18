"""Arm PD step response: peak joint speed and overshoot for kd scale factors (the real arm runs the same PD).

The rate limiter slews the target of each arm joint by +0.4 rad (then back) at its speed limit, the rest held. Reports
per joint: peak |qd| / target-speed limit and overshoot past the final target.

  uv run python scripts/dev/check_arm_damping.py [kd_scale ...] [--interp]
"""

import sys

import torch

from mjlab.envs import ManagerBasedRlEnv

from g1pp.tasks.pick_place.env_cfg import ARM_MAX_VEL, make_env_cfg

INTERP = "--interp" in sys.argv
SCALES = [float(x) for x in sys.argv[1:] if not x.startswith("--")] or [1.0, 2.0, 3.0]
STEP = 0.4
for ks in SCALES:
  cfg = make_env_cfg(num_envs=9, play=True)
  cfg.events.pop("push", None)
  cfg.actions["arm"].speed_scale = (1.0, 1.0)
  cfg.actions["arm"].interpolate = INTERP
  for k in ("pd_gains", "leg_gains", "hand_gains"):
    if k in cfg.events:
      cfg.events[k].params["kp_range"] = (1.0, 1.0)
      cfg.events[k].params["kd_range"] = (ks, ks) if k == "pd_gains" else (1.0, 1.0)
  cfg.events["reset_arm_start"].params["a_fixed"] = 0.0  # start at the ready pose
  cfg.events["reset_arm_start"].params["noise"] = 0.0
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  env.reset()
  term = env.action_manager.get_term("arm")
  robot = env.scene["robot"]
  ids = term._target_ids
  names = [robot.joint_names[i] for i in ids.tolist()]
  import re
  lim = torch.tensor([next(v for p, v in ARM_MAX_VEL.items() if re.fullmatch(p, n)) for n in names], device=env.device)
  hold = torch.zeros(9, env.action_manager.total_action_dim, device=env.device)
  hold[:, :9] = (robot.data.joint_pos[:, ids] + robot.data.encoder_bias[:, ids] - term._offset) / term._scale
  hold[:, 9] = -1.0
  for _ in range(50):  # 1 s: let the stance settle after reset before the step
    env.step(hold)
  q0 = robot.data.joint_pos[:, ids].clone()
  peak = torch.zeros(9, device=env.device)
  over = torch.zeros(9, device=env.device)
  for phase, sgn in ((0, 1.0), (1, 0.0)):
    q_des = q0.clone()
    e = torch.arange(9, device=env.device)
    q_des[e, e] += sgn * STEP  # env j moves joint j only
    a = torch.zeros(9, env.action_manager.total_action_dim, device=env.device)
    a[:, :9] = (q_des - term._offset) / term._scale
    a[:, 9] = -1.0
    for t in range(100):
      env.step(a)
      qd = robot.data.joint_vel[e, ids[e]].abs()
      peak = torch.maximum(peak, qd)
      if phase == 0:
        over = torch.maximum(over, (robot.data.joint_pos[e, ids[e]] - q_des[e, e]) * 1.0)
  print(f"{'interp' if INTERP else 'stairs'} kd x{ks:.1f}: " + "  ".join(f"{n.replace('_joint', '').replace('right_', '')}: peak {float(peak[j] / lim[j]):.2f}x "
                                      f"over {1000 * float(over[j].clamp(min=0)):.0f}mrad" for j, n in enumerate(names)), flush=True)
  del env
