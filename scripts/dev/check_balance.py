"""Check the emulated balance controller (HoldJointsAction balance=True): signs, gains, leg stiffness.

Arm held (zero action), a pitch kick at 1 s and a roll kick at 3 s (alternating sign per env); reports peak tilt after
each kick, tilt at the end and falls for each configuration. Uses the true orientation for this diagnostic only.

  uv run python scripts/dev/check_balance.py [num_envs]
"""

import sys

import torch

from mjlab.envs import ManagerBasedRlEnv

from g1pp.tasks.pick_place.env_cfg import make_env_cfg

N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
KICK = 0.8  # rad/s added to the root angular velocity


def run(kp_scale, pitch, roll, sign_p=1.0, sign_r=1.0):
  cfg = make_env_cfg(num_envs=N, play=True)
  cfg.events.pop("push", None)
  if "leg_gains" in cfg.events:
    cfg.events["leg_gains"].params["kp_range"] = (kp_scale, kp_scale)
    cfg.events["leg_gains"].params["kd_range"] = (kp_scale, kp_scale)
  h = cfg.actions["hold"]
  h.balance = True
  h.ankle_pitch_kp, h.ankle_pitch_kd = (pitch[0], pitch[0]), (pitch[1], pitch[1])
  h.ankle_roll_kp, h.ankle_roll_kd = (roll[0], roll[0]), (roll[1], roll[1])
  h.pitch_sign, h.roll_sign = sign_p, sign_r
  h.delay_steps = (0, 0)
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  env.reset()
  robot = env.scene["robot"]
  sgn = torch.where(torch.arange(N, device=env.device) % 2 == 0, 1.0, -1.0)
  fell = torch.zeros(N, dtype=torch.bool, device=env.device)
  peak_p = torch.zeros(N, device=env.device)
  peak_r = torch.zeros(N, device=env.device)
  T = 250
  for t in range(T):
    if t in (50, 150):
      v = robot.data.root_link_vel_w.clone()
      ax = 4 if t == 50 else 3  # world angular velocity y (pitch) / x (roll)
      v[:, ax] += KICK * sgn
      robot.write_root_link_velocity_to_sim(v)
    env.step(torch.zeros(N, env.action_manager.total_action_dim, device=env.device))
    g = robot.data.projected_gravity_b
    tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1)))
    fell |= env.termination_manager.get_term("robot_fell")
    if 50 <= t < 150:
      peak_p = torch.maximum(peak_p, tilt)
    elif t >= 150:
      peak_r = torch.maximum(peak_r, tilt)
  ok = ~fell
  f = lambda x: float(x[ok].mean()) if ok.any() else float("nan")  # noqa: E731
  print(f"kp x{kp_scale:.2f} pitch fb {pitch} s{sign_p:+.0f} roll fb {roll} s{sign_r:+.0f}: peak tilt after pitch kick "
        f"{f(peak_p):5.2f} deg, after roll kick {f(peak_r):5.2f} deg, end {f(tilt):4.2f} deg, fell {float(fell.float().mean()):.2f}",
        flush=True)
  del env


configs = [
  (1.0, (0, 0), (0, 0)),
  (0.5, (0, 0), (0, 0)),
  (1.0, (0.5, 0.05), (0, 0), 1.0),
  (1.0, (0.5, 0.05), (0, 0), -1.0),
  (1.0, (0, 0), (0.5, 0.05), 1.0, 1.0),
  (1.0, (0, 0), (0.5, 0.05), 1.0, -1.0),
]
for c in configs:
  run(*c)
