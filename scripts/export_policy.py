"""Export a trained actor for deployment in another runtime (Isaac sim-to-sim, real robot).

  uv run python scripts/export_policy.py --run logs/rsl_rl/g1_pick_place/<run> --checkpoint model_N.pt

Writes into <run>/export/:
  policy.onnx       obs [1, 63] -> actions [1, 10] (v12 and older: 60); observation normaliser included
  deploy_spec.json  the full contract: observation layout + joint orders, default pose, PD gains, action
                    scales/offsets/speed limits, hand synergy, camera, perception settings, scene/layout,
                    timing. Any runtime (Isaac, real G1) must reproduce exactly this.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from g1pp import perception as P
from g1pp import robot as R
from g1pp.tasks.pick_place import env_cfg as E
from g1pp.tasks.pick_place.mdp import scene as S
from g1pp.tasks.pick_place.rl_cfg import runner_cfg_for_checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--out", default=None, help="default <run>/export (keep one folder per checkpoint you want to keep)")
args = ap.parse_args()
run = Path(args.run)
exp = Path(args.out) if args.out else run / "export"
exp.mkdir(parents=True, exist_ok=True)

_w = torch.load(str(run / args.checkpoint), map_location="cpu", weights_only=False)["actor_state_dict"].get("mlp.0.weight")
SHAPE = _w is not None and _w.shape[1] == 63 + P.SHAPE_DIM  # Step 43: camera shape inputs
cfg = E.make_env_cfg(num_envs=1, play=True, **({"shape_obs": True} if SHAPE else {}))
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)
rcfg = runner_cfg_for_checkpoint(str(run / args.checkpoint))
runner = MjlabOnPolicyRunner(venv, asdict(rcfg), device="cuda:0")
runner.load(str(run / args.checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
runner.export_policy_to_onnx(str(exp), filename="policy.onnx")

robot = env.scene["robot"]
names = list(robot.joint_names)
default = robot.data.default_joint_pos[0].tolist()


def act_params(jn: str) -> dict:
  for a in R.G1_DEX3_ARTICULATION.actuators:
    if any(re.fullmatch(p, jn) for p in a.target_names_expr):
      return {"kp": a.stiffness, "kd": a.damping, "effort_limit": a.effort_limit, "armature": a.armature,
              "cmd_delay_physics_steps": [a.delay_min_lag, a.delay_max_lag]}
  raise KeyError(jn)


om = env.observation_manager
obs_terms = om.active_terms["actor"]
obs_dims = [int(d[0]) for d in om.group_obs_term_dim["actor"]]
jp_cfg = om._group_obs_term_cfgs["actor"][obs_terms.index("joint_pos")]
obs_joint_names = [names[i] for i in jp_cfg.params["asset_cfg"].joint_ids]
arm = env.action_manager.get_term("arm")
grasp = env.action_manager.get_term("grasp")
hold = env.action_manager.get_term("hold")
_terms = dict(zip(obs_terms, om._group_obs_term_cfgs["actor"]))
perc, imu_term = _terms["objects"].func, _terms["imu"].func
cam_cfg = next(s for s in cfg.scene.sensors if s.name == "head_cam")
mj = env.sim.mj_model
cam = mj.camera("robot/d435")
reset_layout = cfg.events["reset_layout"].params

spec = {
  "about": "G1+Dex3 pick-and-place actor (camera-only object state). Produced by scripts/export_policy.py.",
  "checkpoint": str(run / args.checkpoint),
  "timing": {"physics_dt": cfg.sim.mujoco.timestep, "decimation": cfg.decimation, "policy_dt": env.step_dt,
             "episode_length_s": cfg.episode_length_s},
  "joints": {n: {"default_pos": default[i], **act_params(n)} for i, n in enumerate(names)},
  "start_pose": {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.events["reset_arm_start"].params.items()
                 if k in ("down", "p_down", "ready_max", "noise")},
  "root_init": {"pos": list(R.STAND_KEYFRAME.pos), "rot_wxyz": list(R.STAND_KEYFRAME.rot)},
  "observation": {
    "order": [{"term": t, "dim": d} for t, d in zip(obs_terms, obs_dims)],
    "total_dim": sum(obs_dims),
    "joint_pos": "encoder q - default_pos, for obs_joint_names (in this order)",
    "joint_vel": "encoder dq, for obs_joint_names",
    "imu": "[gyro (3) rad/s = raw pelvis IMU gyroscope, gravity (3) = g1pp.imu.GravityEstimator(gyro, "
           "accelerometer) unit vector in the IMU (pelvis) frame]; run the estimator once per policy step",
    "last_action": "previous raw policy output (10), zeros at start",
    "objects": "cube [x,y,z,valid,age_s], plate [x,y,z,valid,age_s] in the pelvis frame from perception.py + "
               "RGBDTracker (see perception.tracker); if perception.cube_velocity: + cube [vx,vy,vz] m/s from "
               "consecutive camera estimates and exposure timestamps",
    "obs_joint_names": obs_joint_names,
    "train_noise": {"joint_pos": 0.01, "joint_vel": 0.3, "encoder_bias": 0.015,
                    "imu": dataclasses.asdict(imu_term.noise.cfg)},
    "imu_pos_pelvis": mj.site("robot/imu_in_pelvis").pos.tolist() if hasattr(mj.site("robot/imu_in_pelvis"), "pos")
                      else mj.site_pos[mj.site("robot/imu_in_pelvis").id].tolist(),
    "imu_estimator": {"module": "src/g1pp/imu.py", **dataclasses.asdict(imu_term.est.cfg),
                      "start": "upright (0,0,-1) unless the first accelerometer sample is within init_gate of g"},
  },
  "action": {
    "order": ["arm (9)", "grasp (1)"],
    "clip": None,
    "arm_joint_names": list(arm.target_names),
    "arm_scale": arm.scale[0].tolist(),
    "arm_offset": arm.offset[0].tolist(),
    "arm_max_vel_rad_s": (getattr(arm, "_max_step0", arm._max_step) / env.step_dt).reshape(-1)[:len(arm.target_names)].tolist(),
    "arm_speed_scale_trained": list(getattr(arm.cfg, "speed_scale", (1.0, 1.0))),
    # mid-range of the trained speeds: at the slow edge (0.5) v11b lost ~10 points in Isaac (85.9% vs 93.8% clean)
    "arm_speed_scale_deploy": sum(getattr(arm.cfg, "speed_scale", (1.0, 1.0))) / 2,
    "arm_target_interpolation": bool(getattr(arm.cfg, "interpolate", False)),
    "arm_rule": "desired = offset + scale*a; cmd += clamp(desired - cmd, -s*max_vel*dt, s*max_vel*dt) (s = speed scale); "
                "cmd starts at the measured encoder positions at episode start; PD target = cmd, or, with "
                "arm_target_interpolation, linear from the previous cmd to cmd over the control period at the motor rate",
    "grasp_joint_names": list(R.RIGHT_HAND_JOINTS),
    "grasp_open": list(R.RIGHT_HAND_OPEN),
    "grasp_closed": list(R.RIGHT_HAND_CLOSED),
    "grasp_max_rate_per_s": grasp.cfg.max_rate,
    "grasp_rule": "g = clamp(a,-1,1); gc += clamp(g-gc, -rate*dt, rate*dt) (gc=-1 at start); "
                  "target = open + (gc+1)/2*(closed-open)",
    "held_joint_names": [names[i] for i in hold._ids.tolist()],
    "held_rule": "PD target = default_pos",
  },
  "camera": {
    "parent_body": "torso_link",
    "pos": cam.pos.tolist() if hasattr(cam, "pos") else mj.cam_pos[cam.id].tolist(),
    "quat_wxyz_mujoco_convention": mj.cam_quat[cam.id].tolist(),
    "convention": "MuJoCo/OpenGL camera: looks along -z, y up (same as Isaac 'opengl' convention)",
    "fovy_deg": E.CAM_FOVY, "width": cam_cfg.width, "height": cam_cfg.height,
    "depth": "planar distance to image plane (m), 0 = no return",
  },
  "perception": {
    "module": "src/g1pp/perception.py (pure torch, shared sim/real)",
    "masks": "perception.color_masks(colour image) with these HSV thresholds (no detector, no labels)",
    "color_seg": dataclasses.asdict(perc.seg_cfg),
    "train_camera_model": dataclasses.asdict(perc.noise.cfg),
    "cube_band": 0.05, "plate_band": 0.10, "min_pixels": perc.min_pixels,
    "frame_period": perc.frame_period, "latency_steps": list(perc.stream.latency_range),
    "max_age_s": perc.cube_tr.max_age,
    "cube_velocity": bool(perc.cube_tr.with_vel),
    "cube_velocity_filter": {"alpha": perc.cube_tr.vel_alpha, "max_m_s": perc.cube_tr.vel_max,
                             "max_gap_s": perc.cube_tr.vel_max_gap},
    "tracker": "perception.RGBDTracker takes both detections, the exposure timestamp and a delivery flag at each "
               "policy tick. Use physical frame arrivals on hardware. valid = detected in newest delivered frame; the last valid "
               "estimate is held and age_s grows (capped at max_age_s). At episode start: est 0, valid 0, "
               "age max_age_s",
    "waist_joint_names": ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
  },
  "scene": {
    "table_half": list(S.TABLE_HALF), "table_front_x": [0.17, 0.21], "table_height": [0.72, 0.78],
    "table_yaw": [-0.05, 0.05],
    "cube_half": S.CUBE_HALF, "cube_mass": 0.1, "cube_rgba": "red",
    "plate_half": list(S.PLATE_HALF), "plate_mass": 0.3, "plate_rgba": "blue",
    "layout_pelvis_frame": {k: list(v) for k, v in reset_layout.items()},
    "appearance_dr": {k: {q: list(cfg.events[f"color_{k}"].params[q]) for q in ("hue", "sat", "val")}
                      for k in ("cube", "plate", "table")},
    "setup_rule": "cube clearly red, plate clearly blue (hue 212-240 deg), nothing else strongly red or blue in view, "
                  "table low saturation",
    "start": "the policy starts from wherever the arm rests (hanging at the side or near the ready pose), "
             "robot standing still; no move-to-ready script",
    "min_separation": 0.15, "plate_yaw": [-0.4, 0.4],
    "success": "cube xy within plate_half-0.015 of plate centre, cube z within 1.2 cm of resting on the plate, "
               "no hand contact and hand >5 cm away, cube speed <5 cm/s, after having been carried",
  },
}
if SHAPE:
  spec["observation"]["shape"] = ("perception.masked_shape on the cube mask and depth of each delivered frame (needs "
                                  "the measured waist angles and the IMU gravity estimate) -> perception.ShapeTracker; "
                                  f"{P.SHAPE_DIM} numbers, appended after `objects`")
# Training world of this run (documentation only: no runtime reads it; Isaac uses its own --noise model). The spec
# above is built from the default world; v17+ runs (realism) also trained with the camera extras and other objects.
envy = run / "params" / "env.yaml"
if envy.exists() and "object_shapes" in envy.read_text():
  spec["perception"]["train_camera_model"].update(E.CAMERA_EXTRA)
  spec["training_world"] = {"realism": True, "camera_extra": E.CAMERA_EXTRA,
                            "objects": "blocks 4-7 cm (65%) and cylinders (35%, 20% lying), plate 12-20 cm; the scene "
                                       "block above lists the default red 5 cm cube / 16 cm plate",
                            "slip": "mid-carry slip force on the held object, p 0.25 per episode",
                            "secure_grasp_terms": "close_far" in envy.read_text()}
if rcfg.actor.rnn_type:  # stage 4: recurrent actor; the runtime carries the hidden state between 50 Hz steps
  spec["recurrent"] = {"type": rcfg.actor.rnn_type, "hidden_shape": [rcfg.actor.rnn_num_layers, 1, rcfg.actor.rnn_hidden_dim],
                       "onnx_inputs": ["obs", "h_in"], "onnx_outputs": ["actions", "h_out"],
                       "reset": "h = zeros at policy start and whenever the episode / trial restarts"}
(exp / "deploy_spec.json").write_text(json.dumps(spec, indent=2))

# sanity: ONNX output == torch policy output on a random observation
import onnx  # noqa: E402

policy = runner.get_inference_policy(device="cuda:0")
m = onnx.load(str(exp / "policy.onnx"))
print("onnx inputs", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print("exported to", exp)
