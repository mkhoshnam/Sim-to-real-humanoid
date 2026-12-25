"""Demonstration video of the walking policy: a fixed list of commands, one robot, sensor noise on, no pushes.

  uv run python scripts/inspect/walk_video.py --run logs/rsl_rl/g1_walk/<run>

The policy gets only encoders, IMU, its own last action and the command. The simulator renders the picture.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from g1pp.video import use_cpu_gl  # noqa: E402

use_cpu_gl()

import imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_rl_cfg  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from g1pp import robot as R  # noqa: E402
from g1pp.tasks.walk.env_cfg import make_walk_cfg  # noqa: E402

# (seconds, text, velocity command, waist, right arm: shoulder pitch / roll / yaw / elbow or None for hanging)
HANG = None
STEPS = [
  (2, "stand", (0, 0, 0), (0, 0, 0), HANG),
  (4, "walk forward 0.4 m/s", (0.4, 0, 0), (0, 0, 0), HANG),
  (4, "turn left 0.5 rad/s", (0, 0, 0.5), (0, 0, 0), HANG),
  (4, "step sideways 0.2 m/s", (0, 0.2, 0), (0, 0, 0), HANG),
  (3, "walk back 0.25 m/s", (-0.25, 0, 0), (0, 0, 0), HANG),
  (3, "turn right 0.4 rad/s", (0, 0, -0.4), (0, 0, 0), HANG),
  (3, "stand", (0, 0, 0), (0, 0, 0), HANG),
  (3, "lean back to look up", (0, 0, 0), (0, 0, -0.5), HANG),
  (3, "turn the waist left and right", (0, 0, 0), (0.35, 0, -0.3), HANG),
  (2, "turn the waist left and right", (0, 0, 0), (-0.35, 0, -0.3), HANG),
  (3, "right arm reaches out, standing", (0, 0, 0), (0, 0, -0.2), (-1.5, -0.2, 0.3, 0.2)),
  (4, "walking with the arm out", (0.25, 0, 0), (0, 0, -0.2), (-1.5, -0.2, 0.3, 0.2)),
  (2, "stand", (0, 0, 0), (0, 0, 0), HANG),
]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True)
  ap.add_argument("--checkpoint", default=None)
  ap.add_argument("--seed", type=int, default=1)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--out", default="output/video/walking/walking_mujoco.mp4")
  a = ap.parse_args()
  run = Path(a.run)
  ckpt = Path(a.checkpoint) if a.checkpoint else max(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
  if not ckpt.exists():
    ckpt = run / ckpt

  cfg = make_walk_cfg()
  cfg.scene.num_envs = 1
  cfg.terminations.pop("time_out")
  cfg.events.pop("push_robot")
  t = cfg.commands["twist"]
  t.heading_command, t.rel_standing_envs, t.rel_heading_envs, t.rel_forward_envs = False, 0.0, 0.0, 0.0
  t.resampling_time_range, t.debug_vis, t.ranges.heading = (1e9, 1e9), False, None
  cfg.seed = a.seed
  env = ManagerBasedRlEnv(cfg, device=a.device)
  venv = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(venv, asdict(load_rl_cfg("G1-Dex3-Walk")), device=a.device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=a.device)
  policy = runner.get_inference_policy(device=a.device)
  twist, upper, ent = env.command_manager.get_term("twist"), env.action_manager.get_term("upper"), env.scene["robot"]
  upper.manual = True

  spec = mujoco.MjSpec()
  spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                   width=512, height=512, rgb1=(0.55, 0.56, 0.58), rgb2=(0.38, 0.39, 0.42))
  mat = spec.add_material(name="grid", texrepeat=(1.0, 1.0), texuniform=True)
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
  spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(20, 20, 0.1), material="grid")
  spec.worldbody.add_light(pos=(0, 0, 4), dir=(0.2, 0.3, -1), diffuse=(0.6, 0.6, 0.6))
  spec.attach(R.get_spec(), frame=spec.worldbody.add_frame(), prefix="robot/")
  spec.visual.global_.offwidth, spec.visual.global_.offheight = 800, 600
  spec.visual.headlight.ambient[:] = (0.35, 0.35, 0.35)
  m = spec.compile()
  d = mujoco.MjData(m)
  opt = mujoco.MjvOption()
  opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
  ren = mujoco.Renderer(m, 600, 800)
  cam = mujoco.MjvCamera()
  cam.distance, cam.azimuth, cam.elevation = 3.0, 130.0, -18.0
  look = None

  frames, k = [], 0
  guard = torch.inference_mode()
  guard.__enter__()
  env.reset(seed=a.seed)
  obs = venv.get_observations()
  for seconds, text, cmd, waist, arm in STEPS:
    for side in (0, 7):
      upper.arm_command[0, side:side + 7] = upper.arm_rest[0, side:side + 7]
      upper.arm_command[0, side + 3] = 1.45
    if arm is not None:
      upper.arm_command[0, 7:11] = torch.tensor(arm, device=a.device)
    upper.command[0] = torch.tensor(waist, dtype=torch.float32, device=a.device)
    for _ in range(int(seconds / env.step_dt)):
      twist.vel_command_b[0] = torch.tensor(cmd, dtype=torch.float32, device=a.device)
      obs, _, _, _ = venv.step(policy(obs))
      k += 1
      if k % 2:  # 25 pictures a second: real time
        continue
      root = ent.data.root_link_pose_w[0].cpu().numpy().copy()
      root[:3] -= env.scene.env_origins[0].cpu().numpy()
      d.qpos[m.joint("robot/floating_base_joint").qposadr[0]:][:7] = root
      for name, q in zip(ent.joint_names, ent.data.joint_pos[0].cpu().numpy()):
        d.qpos[m.joint("robot/" + name).qposadr[0]] = q
      mujoco.mj_forward(m, d)
      p = d.body("robot/pelvis").xpos
      look = p.copy() if look is None else look + 0.08 * (p - look)
      cam.lookat[:] = look
      ren.update_scene(d, cam, opt)
      img = Image.fromarray(ren.render().copy())
      draw = ImageDraw.Draw(img)
      draw.rectangle((0, 568, 800, 600), fill=(0, 0, 0))
      draw.text((10, 574), f"command: {text}", fill=(255, 255, 255), font_size=18)
      frames.append(np.asarray(img))
  out = ROOT / a.out
  out.parent.mkdir(parents=True, exist_ok=True)
  imageio.mimsave(out, frames, fps=25, macro_block_size=1)
  tilt = math.degrees(math.acos(float(np.clip(-ent.data.projected_gravity_b[0, 2].item(), -1, 1))))
  print(f"video {out} ({len(frames) / 25:.0f} s, checkpoint {ckpt.stem}); tilt at the end {tilt:.0f} deg")


if __name__ == "__main__":
  main()
