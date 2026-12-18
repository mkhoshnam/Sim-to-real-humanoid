"""Render the right Dex3 hand in a few joint configurations (dev check of open/close synergy)."""
import sys, mujoco, numpy as np, imageio
xml = "assets/g1_dex3/g1_dex3.xml"
spec = mujoco.MjSpec.from_file(xml)
spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
# fixed camera looking at right hand
m = spec.compile(); d = mujoco.MjData(m)
configs = {
  "zero": {},
  "fing+": {"index_0": 1.0, "index_1": 1.0, "middle_0": 1.0, "middle_1": 1.0},
  "thumb": {"thumb_0": 0.0, "thumb_1": 0.5, "thumb_2": -1.0},
  "thumb-": {"thumb_0": 0.0, "thumb_1": -0.5, "thumb_2": 1.0},
  "close": {"index_0": 1.0, "index_1": 1.0, "middle_0": 1.0, "middle_1": 1.0, "thumb_1": 0.5, "thumb_2": -1.0},
}
r = mujoco.Renderer(m, 320, 320)
imgs = []
for name, cfg in configs.items():
  d.qpos[:] = 0; d.qpos[2] = 0.8; d.qpos[3] = 1
  for k, v in cfg.items():
    j = m.joint(f"right_hand_{k}_joint"); d.qpos[m.jnt_qposadr[j.id]] = v
  # raise right arm forward so the hand is visible
  for k, v in {"right_shoulder_pitch_joint": -1.2, "right_elbow_joint": 1.0}.items():
    d.qpos[m.jnt_qposadr[m.joint(k).id]] = v
  mujoco.mj_forward(m, d)
  cam = mujoco.MjvCamera(); cam.lookat[:] = d.site("right_grasp").xpos; cam.distance = 0.35
  for az, el in [(90, -20), (180, -60)]:
    cam.azimuth, cam.elevation = az, el
    opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]; opt.sitegroup[:] = 1
    r.update_scene(d, cam, opt); imgs.append(r.render())
  tips = {b: d.body(f"right_hand_{b}_link").xpos.copy() for b in ["thumb_2", "index_1", "middle_1"]}
  print(name, {k: np.round(v - d.site("right_grasp").xpos, 3) for k, v in tips.items()})
grid = np.concatenate([np.concatenate(imgs[i::2], 1) for i in range(2)], 0)
imageio.imwrite(sys.argv[1], grid)
