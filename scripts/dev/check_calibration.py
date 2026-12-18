"""Check the camera hand-eye calibration (g1pp.calib) in simulation.

  screen: a green ball at each candidate spot on the right hand; the v10 policy runs its task so the hand covers the
          workspace; reports marker visibility per spot and saves arm poses where the chosen spot is visible
          (-> src/g1pp/calib_poses.json, the fixed pose list the real robot will visit).
  calib:  camera mount deliberately wrong (+-2 cm, +-2 deg per env); the arm visits the poses; calibration from the
          camera-model images + measured (biased) encoders only. The true mount is read from the simulator for scoring
          only. Reports the mount error before / after, the fit residual and the cube estimate error with each.

  uv run python scripts/dev/check_calibration.py screen|calib [num_envs] [res_scale (calib: 5 -> 640x360)]
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import quat_apply_inverse

from g1pp import calib as C
from g1pp import perception as P
from g1pp import robot as R
from g1pp.tasks.pick_place.env_cfg import make_env_cfg
from g1pp.tasks.pick_place.rl_cfg import ppo_runner_cfg

ROOT = Path(__file__).resolve().parents[2]
MODE = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 32
RUN = sorted((ROOT / "logs/rsl_rl/g1_pick_place").glob("*_v10"))[-1]
POSES = ROOT / "src/g1pp/calib_poses.json"
RES = int(sys.argv[3]) if len(sys.argv) > 3 else 5  # calibration image scale: 5 -> 640x360
NO_ENC_BIAS = "--no_enc_bias" in sys.argv  # diagnostic: perfect arm encoders
SETTLE = 250 if "--long_settle" in sys.argv else 150  # control steps (50 Hz) at each pose before capturing
# screened 2026-12-05 (v10 rollouts, % of frames visible): top 23.5, bottom 2.0, left 26.8, right 16.7, wrist_top
# (0.02, 0, 0.04) 36.6 -> the marker is on a post on top of the wrist (calib.MARKER_POS); re-screen only that spot
CANDIDATES = {"wrist_post": C.MARKER_POS}


def make_env(marker_pos, cam_err=False, res_scale=1):
  cfg = make_env_cfg(num_envs=N)
  cfg.events.pop("push", None)
  for sc in cfg.scene.sensors:  # calibration uses the camera's full resolution (the policy keeps 128x72)
    if sc.name == "head_cam":
      sc.width, sc.height = sc.width * res_scale, sc.height * res_scale

  def spec_fn():
    spec = R.get_spec()
    g = spec.body(C.MARKER_BODY).add_geom()
    g.name = "calib_marker"
    g.type = mujoco.mjtGeom.mjGEOM_SPHERE
    g.size = [C.MARKER_RADIUS, 0, 0]
    g.pos = list(marker_pos)
    g.rgba = [0.15, 0.75, 0.25, 1.0]
    g.group, g.contype, g.conaffinity, g.density = 0, 0, 0, 0.0
    return spec

  cfg.scene.entities["robot"].spec_fn = spec_fn
  if NO_ENC_BIAS:
    cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
  if cam_err:
    cfg.events["cam_pos"].params["ranges"] = (-0.02, 0.02)
    a = np.radians(2.0)
    for k in ("roll_range", "pitch_range", "yaw_range"):
      cfg.events["cam_quat"].params[k] = (-a, a)
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  return env


def perc_term(env):
  om = env.observation_manager
  return dict(zip(om.active_terms["actor"], om._group_obs_term_cfgs["actor"]))["objects"].func


def sense_marker(env, perc, rays=None, win=None, res=None):
  d = env.scene["head_cam"].data
  rgb = perc.noise.corrupt_rgb(d.rgb[..., :3])
  depth = perc.noise.corrupt_depth(d.depth[..., 0])
  m = C.green_mask(rgb)
  if win is not None:
    m = m & win
  r = RES if res is None else res
  pt, ok = C.marker_point_optical(depth, m, rays if rays is not None else perc.rays, min_pixels=6 * r * r)
  return pt, ok, m.sum((1, 2))


def screen():
  arm_names = list(R.RIGHT_ARM_JOINTS)
  best, best_vis, keep = None, -1.0, None
  for name, pos in CANDIDATES.items():
    env = make_env(pos)
    venv = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(venv, asdict(ppo_runner_cfg()), device="cuda:0")
    runner.load(str(RUN / "model_3000.pt"), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
    perc = perc_term(env)
    robot = env.scene["robot"]
    ids, _ = robot.find_joints(arm_names, preserve_order=True)
    obs = venv.get_observations()
    vis, rec = [], []
    with torch.inference_mode():
      for t in range(300):
        obs, *_ = venv.step(policy(obs))
        _, ok, npx = sense_marker(env, perc, res=1)  # screening renders at the policy resolution (128x72)
        vis.append(ok.float().mean().item())
        if t % 5 == 0:
          q = robot.data.joint_pos_biased[:, ids]
          for e in torch.nonzero(ok).flatten().tolist():
            rec.append(q[e].tolist())
    v = float(np.mean(vis))
    print(f"marker {name:9s} {pos}: visible in {100 * v:.1f}% of frames", flush=True)
    if v > best_vis:
      best, best_vis, keep = name, v, rec
    del runner, venv, env
  # pick spread poses by farthest-point sampling on the marker position (torso frame)
  fk = C.MarkerFK(marker_pos=CANDIDATES[best])
  pts = np.array([fk(dict(zip(arm_names, q))) for q in keep])
  sel = [int(np.argmin(pts[:, 2]))]
  dmin = np.linalg.norm(pts - pts[sel[0]], axis=1)
  for _ in range(23):
    i = int(np.argmax(dmin))
    sel.append(i)
    dmin = np.minimum(dmin, np.linalg.norm(pts - pts[i], axis=1))
  poses = [dict(zip(arm_names, [round(x, 4) for x in keep[i]])) for i in sel]
  POSES.write_text(json.dumps({"marker_body": C.MARKER_BODY, "marker_pos": CANDIDATES[best], "poses": poses}, indent=1))
  print(f"best spot: {best} {CANDIDATES[best]}; {len(poses)} poses saved to {POSES} "
        f"(marker spread x {np.ptp(pts[sel, 0]):.2f} y {np.ptp(pts[sel, 1]):.2f} z {np.ptp(pts[sel, 2]):.2f} m)")


def true_torso_T_optical(env):
  m, d = env.sim.mj_model, env.sim.data
  cid, tid = m.camera("robot/d435").id, m.body("robot/torso_link").id
  rc = d.cam_xmat[:, cid].reshape(-1, 3, 3)
  pc = d.cam_xpos[:, cid]
  rt = d.xmat[:, tid].reshape(-1, 3, 3)
  pt = d.xpos[:, tid]
  flip = torch.diag(torch.tensor([1.0, -1.0, -1.0], device=rc.device))
  r = rt.transpose(1, 2) @ rc @ flip
  p = (rt.transpose(1, 2) @ (pc - pt).unsqueeze(-1)).squeeze(-1)
  return r.cpu().numpy(), p.cpu().numpy()


def calib():
  spec = json.loads(POSES.read_text())
  env = make_env(C.MARKER_POS, cam_err=True, res_scale=RES)
  env.reset()
  # calibration is done with the table and the objects out of the way (on the robot: move the table away)
  for nm in ("table", "cube", "plate"):
    ob = env.scene[nm]
    pose = ob.data.root_link_pose_w.clone()
    pose[:, 0] += 5.0
    if nm == "table":  # mocap body
      ob.write_mocap_pose_to_sim(pose, env_ids=torch.arange(N, device=env.device))
    else:
      ob.write_root_link_pose_to_sim(pose)
  perc = perc_term(env)
  robot = env.scene["robot"]
  term = env.action_manager.get_term("arm")
  names = list(term._joint_names) if hasattr(term, "_joint_names") else None
  arm_ids = term._target_ids
  jn = [robot.joint_names[i] for i in arm_ids.tolist()]
  fk = C.MarkerFK(marker_pos=C.MARKER_POS)
  # the camera's own intrinsics (a real D435 reports its factory calibration; here: the simulated camera's fovy)
  cam = env.scene["head_cam"]
  fovy = env.sim.model.cam_fovy[:, env.sim.mj_model.camera("robot/d435").id]
  rays_e = []
  for e in range(N):
    k = P.Intrinsics.from_fovy(cam.cfg.width, cam.cfg.height, float(fovy[e] if fovy.ndim else fovy))
    rays_e.append(P.pixel_rays(k, env.device))
  rays = (torch.stack([r[0] for r in rays_e]), torch.stack([r[1] for r in rays_e]))
  k_nom = P.Intrinsics.from_fovy(cam.cfg.width, cam.cfg.height, 42.0)
  obs_opt = [[] for _ in range(N)]
  diag_cam, diag_fk, qd_cap, pose_diag = [], [], [], []
  obs_tor = [[] for _ in range(N)]
  q_def = robot.data.default_joint_pos[:, arm_ids]
  for pose in spec["poses"]:
    q_des = q_def.clone()
    for k, n in enumerate(jn):
      if n in pose:
        q_des[:, k] = pose[n]
    a = torch.zeros(N, env.action_manager.total_action_dim, device=env.device)
    a[:, :len(jn)] = (q_des - term._offset) / term._scale
    a[:, len(jn)] = -1.0  # hand open
    for _ in range(SETTLE):  # the rate limiter moves the arm slowly, then it settles
      env.step(a)
    qd_cap.append(float(robot.data.joint_vel[:, arm_ids].abs().max(1).values.median()))
    # search window around where FK + the nominal mount predict the marker (robust to other green things)
    qm0 = robot.data.joint_pos_biased
    p_fk = torch.tensor(np.stack([fk({n: float(qm0[e, robot.joint_names.index(n)]) for n in pose}) for e in range(N)]),
                        dtype=torch.float32, device=env.device)
    uv = C.predict_pixel(p_fk, k_nom)
    win = C.window_mask((N, cam.cfg.height, cam.cfg.width), uv, C.search_radius_px(k_nom))
    pts, oks = [], []
    for _ in range(10):  # 10 frames per pose
      env.step(a)
      pt, ok, _ = sense_marker(env, perc, rays, win)
      pts.append(pt)
      oks.append(ok)
    pt = torch.stack(pts).mean(0)
    still = robot.data.joint_vel[:, arm_ids].abs().max(1).values < 0.05  # encoders say the arm is at rest
    vis = torch.stack(oks).all(0)
    ok = vis & still
    pose_diag.append((float(vis.float().mean()), float(still.float().mean()), float((vis & still).float().mean())))
    qm = robot.data.joint_pos_biased  # measured encoders (with the encoder bias), as on the robot
    # (diagnostic only) true marker in the optical and torso frames, to split the error into camera vs kinematics
    mj, dd = env.sim.mj_model, env.sim.data
    gid, cid, tid = mj.geom("robot/calib_marker").id, mj.camera("robot/d435").id, mj.body("robot/torso_link").id
    gw = dd.geom_xpos[:, gid]
    rc, pc = dd.cam_xmat[:, cid].reshape(-1, 3, 3), dd.cam_xpos[:, cid]
    flip = torch.diag(torch.tensor([1.0, -1.0, -1.0], device=gw.device))
    true_opt = ((rc @ flip).transpose(1, 2) @ (gw - pc).unsqueeze(-1)).squeeze(-1)
    rt, ptt = dd.xmat[:, tid].reshape(-1, 3, 3), dd.xpos[:, tid]
    true_tor = (rt.transpose(1, 2) @ (gw - ptt).unsqueeze(-1)).squeeze(-1)
    for e in torch.nonzero(ok).flatten().tolist():
      obs_opt[e].append(pt[e].cpu().numpy())
      obs_tor[e].append(fk({n: float(qm[e, robot.joint_names.index(n)]) for n in pose}))
      diag_cam.append((pt[e] - true_opt[e]).cpu().numpy())
      diag_fk.append(obs_tor[e][-1] - true_tor[e].cpu().numpy())
  dc, df = np.array(diag_cam), np.array(diag_fk)
  print("(diag) per pose: fraction of envs [marker seen, arm still, both]:", [tuple(round(x, 2) for x in t) for t in pose_diag])
  print(f"(diag) median max arm joint speed at capture per pose [rad/s]: {np.round(qd_cap, 3).tolist()}")
  print(f"(diag) camera marker error: mean vec {np.round(1000 * dc.mean(0), 1)} mm, |err| mean {1000 * np.linalg.norm(dc, axis=1).mean():.1f} mm, "
        f"spread (std) {np.round(1000 * dc.std(0), 1)} mm")
  print(f"(diag) FK marker error:     mean vec {np.round(1000 * df.mean(0), 1)} mm, |err| mean {1000 * np.linalg.norm(df, axis=1).mean():.1f} mm, "
        f"spread (std) {np.round(1000 * df.std(0), 1)} mm")
  r_true, p_true = true_torso_T_optical(env)
  r_nom, p_nom = (x.numpy() for x in P.torso_T_optical_nominal())
  rows = []
  for e in range(N):
    if len(obs_opt[e]) < 6:
      rows.append(None)
      continue
    cal = C.calibrate(np.array(obs_opt[e]), np.array(obs_tor[e]))
    rows.append((C.extrinsic_error(r_nom, p_nom, r_true[e], p_true[e]),
                 C.extrinsic_error(cal["R"], cal["p"], r_true[e], p_true[e]), cal["rms_residual_m"], cal["n_used"], cal["ok"]))
  good = [r for r in rows if r is not None]
  a = np.array([[r[0][0], r[0][1], r[1][0], r[1][1], r[2], r[3], r[4]] for r in good])
  print(f"envs calibrated {len(good)}/{N}, poses with marker seen: median {np.median(a[:, 5]):.0f}/{len(spec['poses'])}")
  for i, lab in enumerate(["nominal pos err [mm]", "nominal rot err [deg]", "calibrated pos err [mm]", "calibrated rot err [deg]",
                           "fit rms residual [mm]"]):
    s = 1000 if "mm" in lab else 1
    print(f"  {lab:26s} mean {s * a[:, i].mean():6.2f}  p95 {s * np.percentile(a[:, i], 95):6.2f}  max {s * a[:, i].max():6.2f}")
  print(f"  calibration 'ok' flag: {a[:, 6].mean() * 100:.0f}%")
  # hand-eye consistency (what reaching needs): camera point mapped with the extrinsic vs the encoder-FK point, on
  # held-out poses (leave-one-out); nominal mount for comparison
  loo_cal, loo_nom = [], []
  for e in range(N):
    po, pt_ = np.array(obs_opt[e]), np.array(obs_tor[e])
    if len(po) < 7:
      continue
    for i in range(len(po)):
      m = np.arange(len(po)) != i
      cal_i = C.calibrate(po[m], pt_[m])
      loo_cal.append(np.linalg.norm(cal_i["R"] @ po[i] + cal_i["p"] - pt_[i]))
      loo_nom.append(np.linalg.norm(r_nom @ po[i] + p_nom - pt_[i]))
  print(f"  hand-eye error on held-out poses (reach-relevant): nominal mean {1000 * np.mean(loo_nom):.1f} mm "
        f"(p95 {1000 * np.percentile(loo_nom, 95):.1f}), calibrated mean {1000 * np.mean(loo_cal):.1f} mm "
        f"(p95 {1000 * np.percentile(loo_cal, 95):.1f})")
  # effect on the perceived cube position at a typical cube location (0.45 m ahead of the pelvis, on the table)
  errs_nom, errs_cal, scale_err = [], [], []
  for e, r in enumerate(rows):
    if r is None:
      continue
    cal = C.calibrate(np.array(obs_opt[e]), np.array(obs_tor[e]))
    p_cube_torso = np.array([0.40, -0.15, -0.30])  # typical cube in torso_link
    k_true = float(perc.noise.scale[e])  # this env's depth scale error (camera model)
    p_opt = k_true * (r_true[e].T @ (p_cube_torso - p_true[e]))  # what the camera measures
    errs_nom.append(np.linalg.norm(r_nom @ p_opt + p_nom - p_cube_torso))
    errs_cal.append(np.linalg.norm(cal["R"] @ (cal["depth_scale"] * p_opt) + cal["p"] - p_cube_torso))
    scale_err.append(abs(cal["depth_scale"] * k_true - 1))
  print(f"  cube position error from the mount: nominal mean {1000 * np.mean(errs_nom):.1f} mm (max {1000 * np.max(errs_nom):.1f}), "
        f"calibrated mean {1000 * np.mean(errs_cal):.1f} mm (max {1000 * np.max(errs_cal):.1f})")
  print(f"  depth scale after correction: |error| mean {100 * np.mean(scale_err):.2f}% (camera model: up to 1%)")


screen() if MODE == "screen" else calib()
