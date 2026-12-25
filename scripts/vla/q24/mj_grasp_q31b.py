"""Step 31B.2 (MuJoCo side): matched single-object grasp diagnostic with a frozen policy.

One static, upright object of a FIXED shape and size per run (no lying cylinders, no pusher, no mid-carry slips), one
plate, nominal physics (no startup / interval randomisation, no pushes), clean observations, fixed camera timing and
no motor delay, deploy speed scale 0.75. The exact start states are saved so that Isaac can start from the same states
(scripts/isaac/run_policy.py --init_from ... --object ... --trace ...).

The policy runs unchanged on its usual 63 robot observations. Simulator state (object pose, contacts, grasp site,
success) is recorded for OFFLINE diagnosis only; nothing recorded here is fed back to the policy.

  uv run python scripts/vla/q24/mj_grasp_q31b.py --run <run dir> --checkpoint model_N.pt \
      --object cyl:0.046x0.070 --num_envs 128 --seed 1 --out output/vla/q31b2/mj_v17b_cyl46x70_s1
Object spec: cyl:<diameter>x<height> or box:<x>x<y>x<height> (metres, full sizes).
Writes <out>_init.npz + <out>_init.json (start states for Isaac) and <out>_trace.npz + <out>.json (trace, summary).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from g1pp.tasks.pick_place.env_cfg import make_env_cfg
from g1pp.tasks.pick_place.mdp import quantities
from g1pp.tasks.pick_place.mdp.events import task_state
from g1pp.tasks.pick_place.mdp.scene import TINY
from g1pp.tasks.pick_place.rl_cfg import runner_cfg_for_checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--object", required=True, help="cyl:<diam>x<height> or box:<x>x<y>x<height> (m)")
ap.add_argument("--num_envs", type=int, default=128)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--latency", type=int, default=2, help="fixed camera latency [policy steps] (paired with Isaac)")
ap.add_argument("--frame_period", type=int, default=2)
ap.add_argument("--speed", type=float, default=0.75, help="arm rate-limiter speed scale (deploy value)")
ap.add_argument("--grasp_rate", type=float, default=1.0, help="grasp closing-rate scale (trained range 0.7-1.3)")
ap.add_argument("--close_gate", type=float, default=0.0,
                help="Step 32A exploratory controller wrapper (robot-observable only, 0 = off): keep the grip command "
                "open until the encoder-FK grasp site is within this distance [m] of the delivered camera estimate; "
                "after that the policy's grip command passes unchanged")
ap.add_argument("--lying", action="store_true", help="Step 32A: cylinder starts on its side (world condition)")
ap.add_argument("--shape", action="store_true", help="Step 32A: record object shape features from the robot's own "
                "RGB-D mask at every camera frame (offline observability study; not fed to the policy)")
ap.add_argument("--obj_jitter_mm", type=float, default=0.0,
                help="Step 33: shift the object start by this many mm in a random direction (own generator; the rest of "
                     "the layout is unchanged). Measures outcome sensitivity to the start state. 0 = off")
ap.add_argument("--jitter_seed", type=int, default=0)
# Step 34B (opt-in, all off by default): remove MuJoCo-only evaluation differences against the Isaac runner
ap.add_argument("--no_finger_offset", action="store_true",
                help="Step 34B: zero the per-episode finger target offset (training DR, +-0.05 rad; Isaac has none)")
ap.add_argument("--plain_hold", action="store_true",
                help="Step 34B: legs held at their default targets without the emulated balance feedback (gains and "
                     "delay set to 0, the RNG draws are kept so the layouts stay identical), as in the Isaac runner")
ap.add_argument("--obj_inertia", action="store_true",
                help="Step 34B: give the object body the inertia of its own shape (solid, same mass) instead of the "
                     "5 cm cube's, as Isaac/PhysX computes it")
ap.add_argument("--mj_integrator", default=None, choices=["euler", "implicitfast"],
                help="Step 34C: MuJoCo integrator (default: the task's implicitfast)")
ap.add_argument("--mj_iterations", type=int, default=None, help="Step 34C: MuJoCo solver iterations (default: the task's 10)")
ap.add_argument("--dump_props", default=None,
                help="Step 34C: write the robot's body masses, COMs and inertias (as simulated) to this json")
ap.add_argument("--presettle", type=float, default=0.0,
                help="Step 34C: before the episode, let the standing robot settle for this many seconds (legs at default, "
                     "arm at its measured pose, hand open; physics only), then reset the action and observation buffers "
                     "so the policy starts as after a normal reset, from rest. The start file is written after this. 0 = off")
ap.add_argument("--dump_contacts", default=None,
                help="Step 34C diagnostic: at the last step, write the active contact pairs (body names, distance) per env "
                     "to this json")
ap.add_argument("--hold", action="store_true",
                help="Step 34 diagnostic: ignore the policy, hold the start pose (arm command = start encoders, hand "
                     "open), as run_policy.py --hold in Isaac")
ap.add_argument("--seconds", type=float, default=0.0, help="Step 34 diagnostic: stop after this many seconds (0 = full)")
ap.add_argument("--foff_seed", type=int, default=-1,
                help="Step 34B robustness: draw the +-0.05 rad finger offsets from an own generator with this seed "
                     "(changes per repeat, layouts unchanged). -1 = off")
ap.add_argument("--close_rate", type=float, default=None,
                help="Step 35A: scale of the grip rate limit for closing only (--grasp_rate scales both); default off")
ap.add_argument("--open_rate", type=float, default=None,
                help="Step 35A: scale of the grip rate limit for opening only; default off")
ap.add_argument("--replay", default=None,
                help="Step 35B: npz with 'act' (T, N, 10): apply these raw actions open loop instead of the policy's")
ap.add_argument("--replay_switch", action="store_true",
                help="Step 35C (with --replay): replay only for steps t < until[env] (npz key 'until', (N,)); "
                     "the policy acts afterwards")
# Step 42 (opt-in, all off by default): changed motors, free-space calibration motion, reference-motor matching
ap.add_argument("--perturb", default=None,
                help="Step 42: change the motors of the policy-commanded joints (waist yaw/pitch, arms, fingers), e.g. "
                     "'kd=3', 'kp=0.5', 'delay=20' [physics steps], 'hand_kp=0.4', comma separated")
ap.add_argument("--free_space", action="store_true",
                help="Step 42 calibration: move table, object and plate out of reach (use with --replay)")
ap.add_argument("--match", default=None, help="Step 42: motor models npz (g1pp.motor_match)")
ap.add_argument("--match_mode", default=None, choices=["sense", "cmd", "both", "velpred"])
ap.add_argument("--out", required=True)
a = ap.parse_args()


def parse_object(s):
  kind, dims = s.split(":")
  d = [float(x) for x in dims.split("x")]
  assert (kind == "cyl" and len(d) == 2) or (kind == "box" and len(d) == 3), s
  return kind, d


KIND, DIMS = parse_object(a.object)
torch.manual_seed(a.seed)
np.random.seed(a.seed)
_n_in = torch.load(str(Path(a.run) / a.checkpoint), map_location="cpu",
                  weights_only=False)["actor_state_dict"].get("mlp.0.weight")
cfg = make_env_cfg(num_envs=a.num_envs, push_level=0, body_safety=1.0, realism=True, play=True,
                   **({"shape_obs": True} if _n_in is not None and _n_in.shape[1] == 93 else {}))  # Step 43
cfg.seed = a.seed
shapes_ev = cfg.events["object_shapes"]
for k in [k for k, e in cfg.events.items() if e.mode in ("startup", "interval")]:
  cfg.events.pop(k)  # nominal physics (no DR); object geometry fixed below
# keep the world's shape event, made deterministic (per-env geometry buffers; exact sizes are written after start-up)
assert not a.lying or KIND == "cyl", "--lying needs a cylinder"
shapes_ev.params.update(p_cylinder=1.0 if KIND == "cyl" else 0.0, p_lying=1.0 if a.lying else 0.0,
                        plate_scale=(1.0, 1.0))
if KIND == "cyl":
  shapes_ev.params.update(cyl_radius=(DIMS[0] / 2,) * 2, cyl_half_height=(DIMS[1] / 2,) * 2)
cfg.events["object_shapes"] = shapes_ev
cfg.events.pop("push", None)
if a.obj_jitter_mm > 0:  # Step 33 (opt-in): world-side start perturbation, applied inside the layout reset
  import math  # noqa: E401

  _reset_layout = cfg.events["reset_layout"].func
  _jgen = torch.Generator(device="cuda:0")
  _jgen.manual_seed(100003 + a.jitter_seed)
  _jit_last = {}

  def _reset_layout_jitter(env, env_ids, **kw):
    # intercept the object pose that reset_layout writes and shift its xy (sim data is not refreshed inside the reset)
    c = env.scene["cube"]
    orig = c.write_root_state_to_sim

    def shifted(state, env_ids=None):
      n = state.shape[0]
      phi = torch.rand(n, generator=_jgen, device=state.device) * 2 * math.pi
      sh = torch.stack([torch.cos(phi), torch.sin(phi)], -1) * (a.obj_jitter_mm / 1000.0)
      state = state.clone()
      state[:, :2] += sh
      if n == env.num_envs:
        _jit_last["xy"] = sh.cpu().numpy()
      return orig(state, env_ids=env_ids)

    c.write_root_state_to_sim = shifted
    try:
      _reset_layout(env, env_ids, **kw)
    finally:
      c.write_root_state_to_sim = orig

  cfg.events["reset_layout"].func = _reset_layout_jitter
if "reset_pusher" in cfg.events:
  cfg.events["reset_pusher"].params["slip_p"] = 0.0
objp = cfg.observations["actor"].terms["objects"].params
objp["add_noise"] = False
objp["frame_period"] = a.frame_period
objp["latency_steps"] = (a.latency, a.latency)
for term in cfg.observations["actor"].terms.values():
  if term.params and "add_noise" in term.params:
    term.params["add_noise"] = False
for a_ in cfg.scene.entities["robot"].articulation.actuators:
  a_.delay_min_lag = a_.delay_max_lag = 0
cfg.actions["arm"].speed_scale = (a.speed, a.speed)
if a.perturb:  # Step 42 (opt-in): physics of the policy-commanded motors only
  import dataclasses  # noqa: E401

  _pt = {k: float(v) for k, v in (kv.split("=") for kv in a.perturb.split(","))}
  assert set(_pt) <= {"kp", "kd", "delay", "hand_kp", "hand_kd"}, _pt
  _art = cfg.scene.entities["robot"].articulation
  _new, _hit = [], 0
  for a_ in _art.actuators:
    ex = " ".join(a_.target_names_expr)
    hand = "_hand_" in ex
    if hand or any(k in ex for k in ("waist_yaw", "waist_pitch", "shoulder", "wrist")):
      kp = _pt.get("kp", 1.0) * (_pt.get("hand_kp", 1.0) if hand else 1.0)
      kd = _pt.get("kd", 1.0) * (_pt.get("hand_kd", 1.0) if hand else 1.0)
      a_ = dataclasses.replace(a_, stiffness=a_.stiffness * kp, damping=a_.damping * kd)
      _hit += 1
    _new.append(a_)
  assert _hit == 7, f"perturbed actuator groups: {_hit}"
  _art.actuators = tuple(_new)
if a.free_space:
  cfg.terminations.pop("cube_dropped")
if a.mj_integrator is not None:
  cfg.sim.mujoco.integrator = a.mj_integrator
if a.mj_iterations is not None:
  cfg.sim.mujoco.iterations = a.mj_iterations
cfg.actions["grasp"].rate_scale = (a.grasp_rate, a.grasp_rate)  # 1.0 = nominal (Isaac uses the spec's nominal rate)
assert not (a.no_finger_offset and a.foff_seed >= 0), "--no_finger_offset and --foff_seed exclude each other"
if a.no_finger_offset:
  cfg.actions["grasp"].finger_offset = 0.0  # torch.rand is still drawn (times 0): the RNG stream is unchanged
if a.plain_hold:
  h_ = cfg.actions["hold"]
  for k_ in ("ankle_pitch_kp", "ankle_pitch_kd", "ankle_roll_kp", "ankle_roll_kd", "hip_pitch_kp", "delay_steps"):
    setattr(h_, k_, (0, 0) if k_ == "delay_steps" else (0.0, 0.0))
_foff_log = {}
if a.foff_seed >= 0:
  from g1pp.tasks.pick_place.mdp.actions import GraspSynergyAction

  _fgen = torch.Generator(device="cuda:0")
  _fgen.manual_seed(200003 + a.foff_seed)
  _grasp_reset = GraspSynergyAction.reset

  def _grasp_reset_foff(self, env_ids=None):
    _grasp_reset(self, env_ids)  # keeps its own RNG draws, then the offsets are replaced
    ids_ = torch.arange(self.num_envs, device=self.device) if env_ids is None or isinstance(env_ids, slice) else env_ids
    f_ = (2 * torch.rand(len(ids_), self._foff.shape[1], generator=_fgen, device=self.device) - 1) * 0.05
    self._foff[ids_] = f_
    if len(ids_) == self.num_envs:
      _foff_log["foff"] = self._foff.cpu().numpy().copy()

  GraspSynergyAction.reset = _grasp_reset_foff

ASYM = a.close_rate is not None or a.open_rate is not None
if ASYM:  # Step 35A: separate closing / opening rate limits of the grip command (g rises = closing)
  assert a.grasp_rate == 1.0, "--grasp_rate and --close_rate/--open_rate exclude each other"
  from g1pp.tasks.pick_place.mdp.actions import GraspSynergyAction, synergy_targets
  _CR = 1.0 if a.close_rate is None else a.close_rate
  _OR = 1.0 if a.open_rate is None else a.open_rate

  def _grasp_process_asym(self, actions):
    self._raw[:] = actions
    g = self._raw.clamp(-1.0, 1.0)
    self._g = self._g + torch.minimum(torch.maximum(g - self._g, -self._max_step * _OR), self._max_step * _CR)
    self._target = synergy_targets(self._g, self._open, self._closed)

  GraspSynergyAction.process_actions = _grasp_process_asym

env = ManagerBasedRlEnv(cfg, device="cuda:0")
N, dev = env.num_envs, env.device
# ---- fixed object geometry for every env (sim-side world definition, never an actor input) ----
mj, gs = env.sim.mj_model, env.sim.model.geom_size
g_box, g_cyl = mj.geom("cube/cube_geom").id, mj.geom("cube/cyl_geom").id
assert gs.ndim == 3, "per-env geom sizes expected"
if KIND == "cyl":
  gs[:, g_box] = torch.tensor([TINY] * 3, device=dev, dtype=gs.dtype)
  gs[:, g_cyl] = torch.tensor([DIMS[0] / 2, DIMS[1] / 2, 0.0], device=dev, dtype=gs.dtype)
else:
  gs[:, g_box] = torch.tensor([d / 2 for d in DIMS], device=dev, dtype=gs.dtype)
  gs[:, g_cyl] = torch.tensor([TINY, TINY, 0.0], device=dev, dtype=gs.dtype)
from mjlab.envs.mdp.dr.geom import _recompute_geom_bounds  # noqa: E402
from mjlab.managers.scene_entity_config import SceneEntityCfg  # noqa: E402

cc = SceneEntityCfg("cube", geom_names=("cube_geom", "cyl_geom"))
cc.resolve(env.scene)
_recompute_geom_bounds(env, torch.arange(N, device=dev).int(), cc)
inertia_set = None
if a.dump_props:  # Step 34C (opt-in): robot bodies as simulated (C model; startup DR is removed in this script)
  _rb = [i for i in range(mj.nbody) if mj.body(i).name.startswith("robot/")]
  Path(a.dump_props).write_text(json.dumps({
    "body_names": [mj.body(i).name[len("robot/"):] for i in _rb], "masses": mj.body_mass[_rb].tolist(),
    "ipos": mj.body_ipos[_rb].tolist(), "iquat": mj.body_iquat[_rb].tolist(), "inertia": mj.body_inertia[_rb].tolist(),
    "integrator": int(mj.opt.integrator), "iterations": int(mj.opt.iterations)}, indent=1))
if a.obj_inertia:  # Step 34B: solid-body inertia of the actual object (same mass), shared by all envs
  b_obj = mj.geom("cube/cube_geom").bodyid[0] if hasattr(mj.geom("cube/cube_geom").bodyid, "__len__") else mj.geom("cube/cube_geom").bodyid
  m_obj = float(mj.body_mass[b_obj])
  assert np.allclose(mj.body_ipos[b_obj], 0.0, atol=1e-9), mj.body_ipos[b_obj]
  if KIND == "cyl":
    r_, h_ = DIMS[0] / 2, DIMS[1]
    I_ = [m_obj * (3 * r_ * r_ + h_ * h_) / 12, m_obj * (3 * r_ * r_ + h_ * h_) / 12, m_obj * r_ * r_ / 2]
  else:
    x_, y_, z_ = DIMS
    I_ = [m_obj * (y_ * y_ + z_ * z_) / 12, m_obj * (x_ * x_ + z_ * z_) / 12, m_obj * (x_ * x_ + y_ * y_) / 12]
  bi = env.sim.model.body_inertia
  assert "body_inertia" not in env.sim.expanded_fields, "expected a shared body_inertia field"
  old_I = bi[..., b_obj, :].reshape(-1, 3)[0].tolist()
  assert bi.ndim == 3 and bi.stride(0) == 0, (bi.shape, bi.stride())  # one shared row, broadcast over the envs
  bi[0, b_obj] = torch.tensor(I_, device=dev, dtype=bi.dtype)  # in place: the captured CUDA graph stays valid
  torch.cuda.synchronize()
  from mjlab.sim.sim import RecomputeLevel  # noqa: E402
  env.sim.recompute_constants(RecomputeLevel.set_const_0)
  inertia_set = {"body": int(b_obj), "mass": m_obj, "old": old_I, "new": I_,
                 "read_back": bi[N - 1, b_obj].tolist(),
                 "warp_read_back": env.sim.wp_model.body_inertia.numpy().reshape(-1, mj.nbody, 3)[0, b_obj].tolist()}
  print("OBJ_INERTIA", json.dumps(inertia_set))
st = task_state(env)
st["shape_cyl"][:] = KIND == "cyl"
st["p_lying"][:] = 1.0 if a.lying else 0.0
st["shapes_on"] = True

venv = RslRlVecEnvWrapper(env)
ck = str(Path(a.run) / a.checkpoint)
runner = MjlabOnPolicyRunner(venv, asdict(runner_cfg_for_checkpoint(ck)), device="cuda:0")
runner.load(ck, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
obs, _ = env.reset()  # re-place the objects with the fixed geometry
obs = venv.get_observations()
if a.presettle > 0:  # Step 34C (opt-in): start from a standing robot at rest (a real robot does not drop onto its feet)
  _r = env.scene["robot"]
  _am = env.action_manager
  _arm, _gr = _am.get_term("arm"), _am.get_term("grasp")
  _q = _r.data.joint_pos[:, _arm._target_ids] + _r.data.encoder_bias[:, _arm._target_ids]
  _settle_target = {"init_arm_target": _q.cpu().numpy(),
                    "init_arm_target_names": np.array([_r.joint_names[int(i)] for i in _arm._target_ids])}
  _am.process_action(torch.cat([(_q - _arm._offset) / _arm._scale, -torch.ones(N, 1, device=dev)], -1))
  for _ in range(int(round(a.presettle / env.physics_dt))):
    _arm._sub = env.cfg.decimation  # keep the arm target at the measured start pose (no interpolation ramp)
    _am.apply_action()
    env.scene.write_data_to_sim()
    env.sim.step()
    env.scene.update(dt=env.physics_dt)
  _am.reset()  # arm command re-initialises from the encoders at the first policy step; last action = 0
  env.observation_manager.reset()
  env.sim.forward()
  env.sim.sense()
  env.obs_buf = env.observation_manager.compute(update_history=True)
  obs = venv.get_observations()

robot, cube, plate, table = (env.scene[k] for k in ("robot", "cube", "plate", "table"))
org = env.scene.env_origins
half_h = (DIMS[0] / 2 if a.lying else DIMS[1] / 2) if KIND == "cyl" else DIMS[2] / 2  # resting half height
th = st["table_h"].clone()
z0 = (cube.data.root_link_pos_w[:, 2] - org[:, 2]) - (th + half_h)
if a.presettle > 0:  # report (and keep) envs whose object was disturbed during the settle, e.g. touched by the hand
  _bad = (z0.abs() >= 0.01).nonzero().flatten().tolist()
  print(f"PRESETTLE object not resting in {len(_bad)} envs: {_bad} (max {z0.abs().max():.4f} m)", flush=True)
else:
  assert z0.abs().max() < 0.01, f"object not resting on the table after reset: {z0.abs().max():.4f} m"
sd = env.sim.data
init = {
  "root_pos": (robot.data.root_link_pos_w - org).cpu().numpy(), "root_quat": robot.data.root_link_quat_w.cpu().numpy(),
  "joint_pos": robot.data.joint_pos.cpu().numpy(),
  "table_pos": (sd.mocap_pos[:, 0] - org).cpu().numpy(), "table_quat": sd.mocap_quat[:, 0].cpu().numpy(),
  "cube_pos": (cube.data.root_link_pos_w - org).cpu().numpy(), "cube_quat": cube.data.root_link_quat_w.cpu().numpy(),
  "plate_pos": (plate.data.root_link_pos_w - org).cpu().numpy(), "plate_quat": plate.data.root_link_quat_w.cpu().numpy(),
}
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(f"{out}_init.npz", **{f"init_{k}": v for k, v in init.items()}, **(_settle_target if a.presettle > 0 else {}))
Path(f"{out}_init.json").write_text(json.dumps({"joint_names": list(robot.joint_names), "object": a.object,
                                                "num_envs": N, "seed": a.seed, "lying": a.lying}, indent=1))
if a.free_space:  # Step 42 (opt-in): nothing within reach, for the calibration motion (start file above is unchanged)
  _o = env.scene.env_origins
  _mp = env.sim.data.mocap_pos
  _mp[:, 0, 2] = -5.0
  for _n, _y in (("cube", 0.9), ("plate", -0.9)):
    _st = torch.zeros(N, 13, device=dev)
    _st[:, :3] = _o + torch.tensor([-1.2, _y, 0.05], device=dev)
    _st[:, 3] = 1.0
    env.scene[_n].write_root_state_to_sim(_st)
DELAY = int(_pt.get("delay", 0)) if a.perturb else 0  # extra command delay [physics steps], applied below
MM = None
if a.match:  # Step 42 (opt-in): reads only the policy observation and the policy's own actions
  assert a.match_mode, "--match needs --match_mode"
  from g1pp.motor_match import MotorMatch  # noqa: E402
  MM = MotorMatch(a.match, a.match_mode, str(Path(__file__).resolve().parents[3] / "output/deploy/v17b5400/deploy_spec.json"),
                  a.speed, dev, close_rate=1.0 if a.close_rate is None else a.close_rate,
                  open_rate=1.0 if a.open_rate is None else a.open_rate)
  assert a.grasp_rate == 1.0
if a.match or DELAY:  # Step 42 (opt-in): hook on the targets of the policy-commanded joints
  from collections import deque

  _ent = env.scene["robot"]
  _jn = list(_ent.joint_names)
  _delta = torch.zeros(N, len(_jn), device=dev)
  _spec42 = json.load(open(Path(__file__).resolve().parents[3] / "output/deploy/v17b5400/deploy_spec.json"))["action"]
  _col = torch.tensor([_jn.index(n) for n in _spec42["arm_joint_names"] + _spec42["grasp_joint_names"]], device=dev)
  _set = _ent.set_joint_position_target
  _fifo = {}

  def _set_hooked(position, joint_ids=None, env_ids=None):
    ids = torch.as_tensor(joint_ids, device=dev) if joint_ids is not None and not isinstance(joint_ids, slice) else None
    if ids is not None and torch.isin(ids, _col).any():
      position = position + _delta[:, ids]  # controller side: command correction (zero unless matching)
      if DELAY:  # motor side: the target reaches the motor DELAY physics steps later
        q_ = _fifo.setdefault(tuple(ids.tolist()), deque(maxlen=DELAY + 1))
        q_.append(position.clone())
        position = q_[0]
    return _set(position, joint_ids=joint_ids, env_ids=env_ids)

  _ent.set_joint_position_target = _set_hooked
if a.shape:  # the robot's own camera term (its rgb / depth / colour mask of the last captured frame)
  import sys  # noqa: E401
  sys.path.insert(0, str(Path(__file__).parent))
  import q32_shape as QS  # noqa: E402
  from g1pp.tasks.pick_place.mdp.observations import object_perception  # noqa: E402
  om = env.observation_manager
  pterm = [c.func for c in om._group_obs_term_cfgs["actor"] if isinstance(c.func, object_perception)][0]
  wid = torch.tensor([list(robot.joint_names).index(n) for n in ("waist_yaw_joint", "waist_roll_joint",
                                                                 "waist_pitch_joint")], device=dev)
  shp, shp_cap, last_id = [], [], None

jn = list(robot.joint_names)
HAND = ["right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint", "right_hand_index_0_joint",
        "right_hand_index_1_joint", "right_hand_middle_0_joint", "right_hand_middle_1_joint"]
hid = torch.tensor([jn.index(n) for n in HAND], device=dev)
bn = list(robot.body_names)
TIPS = ["right_hand_thumb_2_link", "right_hand_index_1_link", "right_hand_middle_1_link", "right_wrist_yaw_link"]
tid = torch.tensor([bn.index(n) for n in TIPS], device=dev)
T = int(env.max_episode_length)
if a.seconds > 0:
  T = min(T, int(round(a.seconds / env.step_dt)))
if a.hold:  # raw action that maps to the start encoders (desired = raw * scale + default offset); hand open
  arm_t = env.action_manager.get_term("arm")
  q_arm0 = robot.data.joint_pos[:, arm_t._target_ids] + robot.data.encoder_bias[:, arm_t._target_ids]
  hold_act = torch.cat([(q_arm0 - arm_t._offset) / arm_t._scale, -torch.ones(N, 1, device=dev)], -1)
REPLAY = None
if a.replay:
  REPLAY = torch.as_tensor(np.load(a.replay)["act"], dtype=torch.float32, device=dev)
  assert REPLAY.shape[1:] == (N, 10), f"replay shape {tuple(REPLAY.shape)} does not match {N} envs x 10"
UNTIL = None
if a.replay_switch:
  assert REPLAY is not None, "--replay_switch needs --replay"
  UNTIL = torch.as_tensor(np.load(a.replay)["until"], dtype=torch.long, device=dev)
  assert UNTIL.shape == (N,)
tr = {k: [] for k in ("obs", "obj_pos", "obj_quat", "d_g", "c_thumb", "c_fing", "c_palm", "hand_q", "hand_tgt",
                      "tips", "root_pos", "alive")}
alive = torch.ones(N, dtype=torch.bool, device=dev)
succ_ever = torch.zeros(N, dtype=torch.bool, device=dev)
fell = torch.zeros(N, dtype=torch.bool, device=dev)
kept = torch.zeros(N, dtype=torch.bool, device=dev)
carried_ever = torch.zeros(N, dtype=torch.bool, device=dev)
if a.close_gate > 0:
  from g1pp import safety as SF  # noqa: E402
  _spec = json.load(open(Path(__file__).resolve().parents[3] / "output/deploy/v17b5400/deploy_spec.json"))
  _oj = _spec["observation"]["obs_joint_names"]
  GDEF = torch.tensor([_spec["joints"][n]["default_pos"] for n in _oj], dtype=torch.float32, device=dev)
  GFK = SF.ChainFK(SF.Chain.load(str(Path(__file__).resolve().parents[3] / "output/vla/q30/right_grasp_chain.json")),
                   _oj, dev)
gate_open = torch.zeros(N, dtype=torch.bool, device=dev)
for t in range(T):
  obs_in = obs
  if MM is not None:
    assert MM.mode == "cmd" or hasattr(obs, "keys")
    if MM.mode == "cmd":
      MM.observe(obs["actor"] if hasattr(obs, "keys") else obs)
    else:
      obs_in = obs.clone()
      obs_in["actor"] = MM.observe(obs["actor"])
  with torch.no_grad():
    act = policy(obs_in)
  if a.hold:
    act = hold_act.clone()
  if REPLAY is not None and UNTIL is not None:  # Step 35C (opt-in): replay before the switch step, policy after
    act = torch.where((t < UNTIL)[:, None], REPLAY[min(t, REPLAY.shape[0] - 1)], act)
  elif REPLAY is not None:  # Step 35B (opt-in): open-loop replay of recorded raw actions
    act = REPLAY[min(t, REPLAY.shape[0] - 1)].clone()
  if a.close_gate > 0:  # robot-side wrapper: inputs are the policy's own observation (encoders + camera estimate)
    o_ = obs["actor"] if hasattr(obs, "keys") else obs
    site_ = GFK(o_[:, :17] + GDEF)["site"]
    near_ = (o_[:, 53] > 0.5) & (torch.norm(site_ - o_[:, 50:53], dim=-1) < a.close_gate)
    gate_open |= near_
    act = act.clone()
    act[:, 9] = torch.where(gate_open, act[:, 9], torch.full_like(act[:, 9], -1.0))
  tr["obs"].append(obs["actor"].cpu().numpy() if hasattr(obs, "keys") else obs.cpu().numpy())
  if MM is not None:
    _delta[:, _col] = MM.command(act)
  with torch.no_grad():
    obs, _, dones, _ = venv.step(act)
  q = quantities(env)
  d = robot.data
  # state after the step (before an auto-reset would have replaced it, dones envs are masked by `alive` below)
  tr["obj_pos"].append((cube.data.root_link_pos_w - org).cpu().numpy())
  tr["obj_quat"].append(cube.data.root_link_quat_w.cpu().numpy())
  tr["d_g"].append(q.d_grasp_cube.cpu().numpy())
  tr["c_thumb"].append(q.contact_thumb.cpu().numpy())
  tr["c_fing"].append(q.contact_fingers.cpu().numpy())
  tr["c_palm"].append(q.contact_palm.cpu().numpy())
  tr["hand_q"].append(d.joint_pos[:, hid].cpu().numpy())
  tr["hand_tgt"].append(d.joint_pos_target[:, hid].cpu().numpy())
  tr["tips"].append((d.body_link_pos_w[:, tid] - org[:, None]).cpu().numpy())
  tr["root_pos"].append((d.root_link_pos_w - org).cpu().numpy())
  tr["alive"].append(alive.cpu().numpy())
  if a.shape:  # features of the frame captured during this step's observation (shows the state after this step)
    dbg = pterm.debug
    cap = "depth" in dbg and id(dbg["depth"]) != last_id
    if cap:
      last_id = id(dbg["depth"])
      f_ = QS.shape_feats(dbg["depth"], dbg["mask_cube"], pterm.rays, robot.data.joint_pos_biased[:, wid])
      shp.append(f_.cpu().numpy())
    else:
      shp.append(np.full((N, QS.F), np.nan, np.float32))
    shp_cap.append(cap)
  f_now = alive & env.termination_manager.get_term("robot_fell")
  succ_ever |= alive & q.success
  carried_ever |= alive & st["carried"]
  fell |= f_now
  dn = dones.bool() & alive
  kept = torch.where(dn & ~f_now, q.success, kept) if t < T - 1 else torch.where(alive, q.success, kept)
  alive &= ~dones.bool()
if a.dump_contacts:  # Step 34C (opt-in, offline diagnostic): contact pairs at the final state
  _wd = env.sim.wp_data
  _n = int(_wd.nacon.numpy()[0])
  _g = _wd.contact.geom.numpy()[:_n]
  _w = _wd.contact.worldid.numpy()[:_n]
  _dist = _wd.contact.dist.numpy()[:_n]
  _bn = lambda g: mj.body(int(mj.geom_bodyid[int(g)])).name  # noqa: E731
  _cd = {}
  for (_g1, _g2), _e, _d in zip(_g, _w, _dist):
    _cd.setdefault(int(_e), []).append([_bn(_g1), _bn(_g2), float(_d)])
  Path(a.dump_contacts).write_text(json.dumps(_cd))
np.savez_compressed(f"{out}_trace.npz", **{k: np.stack(v) for k, v in tr.items()}, table_h=th.cpu().numpy(),
                    half_h=half_h, success_ever=succ_ever.cpu().numpy(), kept=kept.cpu().numpy(),
                    carried_ever=carried_ever.cpu().numpy(), fell=fell.cpu().numpy(),
                    **({"shape": np.stack(shp).astype(np.float32), "shape_cap": np.array(shp_cap),
                        "shape_state_offset": 0} if a.shape else {}),
                    **({"jitter_xy": _jit_last["xy"]} if a.obj_jitter_mm > 0 else {}),
                    **({"foff": _foff_log["foff"]} if a.foff_seed >= 0 else {}))
res = {"engine": "mujoco", "run": a.run, "checkpoint": a.checkpoint, "object": a.object, "seed": a.seed,
       "num_envs": N, "latency": a.latency, "frame_period": a.frame_period, "speed": a.speed, "grasp_rate": a.grasp_rate, "close_gate": a.close_gate, "obj_jitter_mm": a.obj_jitter_mm, "jitter_seed": a.jitter_seed,
       **({"hold": True} if a.hold else {}), **({"presettle": a.presettle} if a.presettle > 0 else {}),
       **({"mj_integrator": a.mj_integrator} if a.mj_integrator else {}), **({"mj_iterations": a.mj_iterations} if a.mj_iterations else {}), **({"seconds": a.seconds} if a.seconds > 0 else {}),
       **({"no_finger_offset": True} if a.no_finger_offset else {}), **({"plain_hold": True} if a.plain_hold else {}),
       **({"obj_inertia": inertia_set} if a.obj_inertia else {}), **({"foff_seed": a.foff_seed} if a.foff_seed >= 0 else {}),
       **({"close_rate": a.close_rate, "open_rate": a.open_rate} if ASYM else {}),
       **({"perturb": a.perturb} if a.perturb else {}), **({"free_space": True} if a.free_space else {}),
       **({"match": a.match, "match_mode": a.match_mode} if a.match else {}),
       **({"replay": a.replay} if REPLAY is not None else {}), **({"replay_switch": True} if UNTIL is not None else {}),
       "success_ever": int(succ_ever.sum()), "kept": int(kept.sum()), "carried_ever": int(carried_ever.sum()),
       "fell": int(fell.sum()), "kept_list": kept.cpu().numpy().astype(int).tolist(),
       "carried_list": carried_ever.cpu().numpy().astype(int).tolist()}
Path(f"{out}.json").write_text(json.dumps(res, indent=1))
print("RESULT " + json.dumps({k: v for k, v in res.items() if not k.endswith("_list")}))
