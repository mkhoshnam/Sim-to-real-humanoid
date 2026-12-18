"""Physics check: can the Dex3 synergy hold the cube while the arm lifts? (scripted, dev only)."""

import torch

from g1pp.video import EnvVideo, use_cpu_gl

use_cpu_gl()
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.utils.lab_api.math import quat_from_euler_xyz  # noqa: E402

from g1pp.tasks.pick_place.env_cfg import make_env_cfg  # noqa: E402
from g1pp.tasks.pick_place.mdp import quantities  # noqa: E402

N = 16
cfg = make_env_cfg(num_envs=N)
cfg.events.pop("push")
cfg.terminations.pop("cube_dropped")
env = ManagerBasedRlEnv(cfg, device="cuda:0")
env.reset()
robot, cube = env.scene["robot"], env.scene["cube"]
sid = robot.find_sites(("right_grasp",))[0][0]
vid = EnvVideo(env, 0, distance=1.2)
act = torch.zeros(N, 10, device=env.device)
# per-env cube yaw relative to the hand frame: try a spread of orientations
yaw = torch.linspace(-0.7, 0.7, N, device=env.device)
z = torch.zeros_like(yaw)
for i in range(150):
  if i < 25:  # pin the cube at the grasp point while the hand closes
    g = robot.data.site_pos_w[:, sid]
    hq = robot.data.site_quat_w[:, sid]
    q = quat_from_euler_xyz(z, z, yaw)
    from mjlab.utils.lab_api.math import quat_mul
    st = torch.cat([g, quat_mul(hq, q), torch.zeros(N, 6, device=env.device)], -1)
    cube.write_root_state_to_sim(st)
  act[:, 9] = -1.0 if i < 3 else 1.0  # close
  if i >= 40:  # raise the arm: shoulder pitch up (negative), keep elbow
    act[:, 2] = -min((i - 40) / 40, 1.0) * 1.0
  env.step(act)
  if i % 3 == 0:
    vid.capture()
q = quantities(env)
dz = (q.cube_w[:, 2] - q.grasp_w[:, 2])
print("cube-grasp dist at end:", q.d_grasp_cube.cpu().numpy().round(3))
print("cube lift above table:", q.lift.cpu().numpy().round(3))
print("grasped flags:", q.grasped.cpu().numpy().astype(int))
print("finger closure joint pos (env0):", robot.data.joint_pos[0, robot.find_joints((r"right_hand_.*",), preserve_order=True)[0]].cpu().numpy().round(2))
import mujoco  # noqa: E402
m = env.sim.mj_model
for e in range(4):
  vid.e = e; vid._sync(); dd = vid.d
  cg = m.geom("cube/cube_geom").id
  touching = [m.geom(c.geom1 if c.geom2 == cg else c.geom2).name for c in dd.contact[:dd.ncon] if cg in (c.geom1, c.geom2)]
  print(f"env{e} cube contacts:", touching)
vid.e = 0
vid.save("/tmp/g1pp_grasp.mp4")
import imageio  # noqa: E402
import numpy as np  # noqa: E402

fr = [f for f in imageio.get_reader("/tmp/g1pp_grasp.mp4")]
imageio.imwrite("/tmp/g1pp_grasp.png", np.concatenate([fr[5], fr[15], fr[-1]], 1))
