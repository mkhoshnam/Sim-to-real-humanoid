"""Does the walking policy do what it is told? Fixed velocity commands, measured displacement and falls.

  uv run python scripts/inspect/walk_check.py --run logs/rsl_rl/g1_walk/<run>

64 robots per command, 8 s, sensor noise on, no pushes. Three postures, as the inspection round uses them: arms
hanging, leaning back to look up, and the right arm reaching out to press. Velocities and "drift" (how far a robot
ends from where it was after the start-up, divided by the time) are true simulator values (scoring only).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import mjlab  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg

from g1pp.tasks.walk.env_cfg import make_walk_cfg

COMMANDS = {"stand": (0.0, 0.0, 0.0), "forward 0.4": (0.4, 0.0, 0.0), "forward 0.15": (0.15, 0.0, 0.0),
            "back 0.25": (-0.25, 0.0, 0.0), "left 0.2": (0.0, 0.2, 0.0), "right 0.12": (0.0, -0.12, 0.0),
            "turn left 0.5": (0.0, 0.0, 0.5), "turn right 0.2": (0.0, 0.0, -0.2)}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True)
  ap.add_argument("--checkpoint", default=None)
  ap.add_argument("--device", default="cuda:0")
  a = ap.parse_args()
  run = Path(a.run)
  ckpt = Path(a.checkpoint) if a.checkpoint else max(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
  if not ckpt.exists():
    ckpt = run / ckpt
  per = 64
  cfg = make_walk_cfg()
  cfg.scene.num_envs = per * len(COMMANDS)
  cfg.terminations.pop("time_out")
  cfg.events.pop("push_robot")
  t = cfg.commands["twist"]
  t.heading_command, t.rel_standing_envs, t.rel_heading_envs, t.rel_forward_envs = False, 0.0, 0.0, 0.0
  t.resampling_time_range, t.debug_vis, t.ranges.heading = (1e9, 1e9), False, None
  env = ManagerBasedRlEnv(cfg, device=a.device)
  venv = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(venv, asdict(load_rl_cfg("G1-Dex3-Walk")), device=a.device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=a.device)
  policy = runner.get_inference_policy(device=a.device)
  cmd = torch.tensor(list(COMMANDS.values()), device=a.device).repeat_interleave(per, 0)
  twist, upper = env.command_manager.get_term("twist"), env.action_manager.get_term("upper")
  upper.manual = True
  ent = env.scene["robot"]
  print(f"checkpoint {ckpt.stem}")
  torch.set_grad_enabled(False)
  # (waist pitch, right arm: shoulder pitch / roll / yaw, elbow)
  postures = {"arms hanging": (0.0, None), "lean back to look": (-0.5, None), "pressing": (-0.2, (-1.5, -0.2, 0.3, 0.2))}
  for posture, (lean, arm) in postures.items():
    with torch.inference_mode():
      env.reset(seed=1)
    with torch.inference_mode():
      upper.command[:] = 0.0
      upper.arm_command[:] = upper.arm_rest
      upper.command[:, 2] = lean
      for side in (0, 7):
        upper.arm_command[:, side + 3] = 1.45
      if arm is not None:
        upper.arm_command[:, 7:11] = torch.tensor(arm, device=a.device)
    obs = venv.get_observations()
    fell = torch.zeros(env.num_envs, dtype=torch.bool, device=a.device)
    vsum = torch.zeros(env.num_envs, 3, device=a.device)
    n = torch.zeros(env.num_envs, device=a.device)
    start = None
    with torch.inference_mode():
      for step in range(int(8.0 / env.step_dt)):
        twist.vel_command_b[:] = cmd
        obs, _, dones, _ = venv.step(policy(obs))
        fell |= env.termination_manager.get_term("fell_over")
        if step * env.step_dt > 2.0:  # after the start-up
          if start is None:
            start = ent.data.root_link_pos_w[:, :2].clone()
          live = ~fell
          v = torch.cat((ent.data.root_link_lin_vel_b[:, :2], ent.data.root_link_ang_vel_b[:, 2:]), 1)
          vsum[live] += v[live]
          n[live] += 1
    mean = vsum / n.clamp(min=1)[:, None]
    drift = (ent.data.root_link_pos_w[:, :2] - start).norm(dim=1) / 6.0
    print(f"\nposture: {posture}\n{'command (vx, vy, turn)':28s} {'measured (mean over robots)':32s} fell  drift m/s")
    for i, name in enumerate(COMMANDS):
      s = slice(i * per, (i + 1) * per)
      m = mean[s].mean(0).tolist()
      print(f"{name:14s} {str(COMMANDS[name]):14s} ({m[0]:+.2f}, {m[1]:+.2f}, {m[2]:+.2f})"
            f"{'':12s} {int(fell[s].sum())}/{per}  {float(drift[s][~fell[s]].mean()):.3f}")


if __name__ == "__main__":
  main()
