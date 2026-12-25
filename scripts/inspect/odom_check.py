"""Leg odometry against the simulator (scoring only): walking and standing with the arm held out.

  uv run python scripts/inspect/odom_check.py <walk run dir>
"""

import math
import sys
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import approach as A  # noqa: E402
import odometry as OD  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_rl_cfg  # noqa: E402

N, T = 16, 300  # robots, control steps (6 s)
CASES = {"stand": ((0, 0, 0), None), "stand, arm out": ((0, 0, 0), (-1.0, -0.4, 0.0, 0.2)),
         "forward 0.4": ((0.4, 0, 0), None), "forward 0.12": ((0.12, 0, 0), None), "side 0.15": ((0, 0.15, 0), None),
         "back 0.15": ((-0.15, 0, 0), None), "turn 0.4": ((0, 0, 0.4), None)}


def main():
  run = Path(sys.argv[1])
  cfg = A.make_walk_cfg()
  cfg.scene.num_envs = N
  cfg.terminations.pop("time_out")
  cfg.events.pop("push_robot")
  t = cfg.commands["twist"]
  t.heading_command, t.rel_standing_envs, t.rel_heading_envs, t.rel_forward_envs = False, 0.0, 0.0, 0.0
  t.resampling_time_range, t.ranges.heading = (1e9, 1e9), None
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  venv = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(venv, asdict(load_rl_cfg("G1-Dex3-Walk")), device="cuda:0")
  runner.load(str(max(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))), load_cfg={"actor": True},
              strict=True, map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  upper, twist, ent = env.action_manager.get_term("upper"), env.command_manager.get_term("twist"), env.scene["robot"]
  upper.manual = True
  names = list(ent.joint_names)
  legs = [names.index(n) for n in OD.LEG]
  m = env.sim.mj_model
  s = m.sensor("robot/imu_ang_vel")
  g_sl = slice(int(s.adr[0]), int(s.adr[0]) + 3)
  rng = np.random.default_rng(0)

  def pose():
    p = ent.data.root_link_pos_w[:, :2].cpu().numpy().copy()
    q = ent.data.root_link_quat_w.cpu().numpy()
    return p, np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))

  guard = torch.inference_mode()
  guard.__enter__()  # held in a variable, or it is left at once
  for label, (cmd, arm) in CASES.items():
    env.reset(seed=3)
    for side in (0, 7):
      upper.arm_command[:, side + 3] = 1.45
    obs = venv.get_observations()
    for _ in range(50):
      twist.vel_command_b[:] = 0.0
      obs, _, _, _ = venv.step(policy(obs))
    p0, y0 = pose()
    log = []
    for k in range(T):
      twist.vel_command_b[:] = torch.tensor(cmd, dtype=torch.float32, device="cuda:0")
      if arm is not None:  # right arm forward after 1 s
        if k == 50:
          upper.arm_command[:, 7:11] = torch.tensor(arm, dtype=torch.float32, device="cuda:0")
      obs, _, _, _ = venv.step(policy(obs))
      q = (ent.data.joint_pos[:, legs] + ent.data.encoder_bias[:, legs]).cpu().numpy()
      gyro = env.sim.data.sensordata[:, g_sl].cpu().numpy() + rng.normal(0, 0.02, (N, 3))
      log.append((q + rng.uniform(-0.005, 0.005, q.shape), gyro, env._g1pp_gravity.cpu().numpy().copy()))
    p1, y1 = pose()
    dw = p1 - p0
    true = np.stack((np.cos(y0) * dw[:, 0] + np.sin(y0) * dw[:, 1], -np.sin(y0) * dw[:, 0] + np.cos(y0) * dw[:, 1]), 1)
    turn = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi
    line = (f"{label:15s} moved {np.median(np.linalg.norm(true, axis=1)) * 100:6.1f} cm "
            f"(x {np.median(true[:, 0]) * 100:6.1f}) turned {np.degrees(np.median(np.abs(turn))):5.1f} deg | error cm:")
    for name, kw in VARIANTS.items():
      est, yaw = np.zeros((N, 2)), np.zeros(N)
      for i in range(N):
        odo = Odo(**kw)
        for q, gyro, grav in log:
          up = -grav[i] / np.linalg.norm(grav[i])
          dyaw = float(gyro[i] @ up) * env.step_dt
          d = odo.update(q[i], A.level_from(grav[i]), dyaw)
          c, sn = math.cos(yaw[i]), math.sin(yaw[i])
          est[i] += (c * d[0] - sn * d[1], sn * d[0] + c * d[1])
          yaw[i] += dyaw
      line += f"  {name} {np.median(np.linalg.norm(est - true, axis=1)) * 100:5.1f} (x {np.median(est[:, 0]) * 100:6.1f})"
    print(line, flush=True)


class Odo(OD.Odometry):
  """Variants: which points of the soles may be the fixed one, and how sharply the lowest is chosen."""

  model = None

  def __init__(self, points, tau):
    if Odo.model is None:
      base = OD.Odometry()
      Odo.model = (base.m, base.adr, base.feet)
    self.m, self.adr, self.feet = Odo.model
    self.d = mujoco.MjData(self.m)
    self.points, self.tau, self.prev = np.array(points), tau, None

  def update(self, q_leg, level_R, dyaw):
    m, d = self.m, self.d
    d.qpos[:] = m.qpos0
    d.qpos[:3] = 0.0
    d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    d.qpos[self.adr] = q_leg
    mujoco.mj_kinematics(m, d)
    p = np.concatenate([(d.xpos[b] + self.points @ d.xmat[b].reshape(3, 3).T) for b in self.feet]) @ level_R.T
    prev, self.prev = self.prev, p
    if prev is None:
      return np.zeros(2)
    z = 0.5 * (p[:, 2] + prev[:, 2])
    w = np.exp(-(z - z.min()) / self.tau)
    c, s = math.cos(dyaw), math.sin(dyaw)
    Rz = np.array([[c, -s], [s, c]])
    return (w[:, None] * (prev[:, :2] - p[:, :2] @ Rz.T)).sum(0) / w.sum()


MID = [(0.035, 0.0, -0.035)]
SOLE = [(x, y, -0.035) for x, y in ((-0.05, -0.018), (-0.05, 0.018), (0.04, -0.026), (0.04, 0.026), (0.12, -0.012),
                                    (0.12, 0.012))]
VARIANTS = {"mid4": dict(points=MID, tau=0.004), "mid2": dict(points=MID, tau=0.002),
            "sole4": dict(points=SOLE, tau=0.004), "sole2": dict(points=SOLE, tau=0.002),
            "sole1": dict(points=SOLE, tau=0.001)}


if __name__ == "__main__":
  main()
