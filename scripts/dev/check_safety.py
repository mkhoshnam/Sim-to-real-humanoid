"""Runtime safety layer (src/g1pp/safety.py) in MuJoCo with a trained policy: calibration, false trips, injected faults.

  # 1. normal episodes, observe mode: distributions of the measured signals -> calibrated config
  uv run python scripts/dev/check_safety.py --run <run> --checkpoint model_N.pt --phase calib --seed 1 \
         --write_cfg output/dev/safety/safety_cfg.json
  # 2. fresh seed, calibrated config, observe mode: false-trip rate
  uv run python scripts/dev/check_safety.py ... --phase observe --cfg output/dev/safety/safety_cfg.json --seed 2
  # 3. injected faults, enforce mode (half the envs injected, half control)
  uv run python scripts/dev/check_safety.py ... --phase inject --fault table|table_ws|push|camera|slap --cfg ...

The monitor reads only robot-side signals: encoder position/velocity, joint torque (qfrc_actuator here, tau_est on the
robot), the IMU orientation (pelvis quaternion here) and the commanded arm target. The per-env table height used for
the workspace floor is the emulation of a setup constant the operator measures once; it never reaches the policy.
Sim truth (contacts, table height, success) is read here only to score the monitor.
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from g1pp import safety as S
from g1pp.tasks.pick_place.env_cfg import ARM_MAX_VEL, make_env_cfg
from g1pp.tasks.pick_place.mdp import quantities
from g1pp.tasks.pick_place.mdp.scene import TABLE_HALF
from g1pp.tasks.pick_place.rl_cfg import runner_cfg_for_checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--phase", required=True, choices=["calib", "observe", "inject"])
ap.add_argument("--fault", default="table", choices=["table", "table_ws", "push", "camera", "slap"])
ap.add_argument("--cfg", default=None)
ap.add_argument("--write_cfg", default=None)
ap.add_argument("--level", type=int, default=4)
ap.add_argument("--p_static", type=float, default=0.3)
ap.add_argument("--num_envs", type=int, default=128)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--t0", type=int, default=120, help="injection step (50 Hz)")
ap.add_argument("--out", default=None)
ap.add_argument("--contacts", action="store_true", help="replay sampled states on CPU MuJoCo and tally arm contacts")
a = ap.parse_args()
torch.manual_seed(a.seed)

cfg = make_env_cfg(num_envs=a.num_envs, push_level=a.level, p_static=a.p_static)
cfg.seed = a.seed
cfg.events.pop("push")
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)
runner = MjlabOnPolicyRunner(venv, asdict(runner_cfg_for_checkpoint(str(Path(a.run) / a.checkpoint))), device="cuda:0")
runner.load(str(Path(a.run) / a.checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
dev = env.device
N, T = env.num_envs, int(env.max_episode_length)
robot = env.scene["robot"]
rb = robot.data
arm = env.action_manager.get_term("arm")
grasp = env.action_manager.get_term("grasp")
names = tuple(arm._target_names)
jids = arm._target_ids
mj = env.sim.mj_model

# ---- monitor
chain = S.Chain.from_mjcf(str(Path("assets/g1_dex3/g1_dex3.xml")), points={"wrist": "right_wrist_roll_link"})
fk = S.ChainFK(chain, names, device=dev)
q_range = torch.tensor([mj.jnt_range[mj.joint("robot/" + n).id] for n in names])
cmd_vel = []
import re  # noqa: E402

for n in names:
  cmd_vel.append(next(v for pat, v in ARM_MAX_VEL.items() if re.fullmatch(pat, n)))
scfg = S.load_cfg(a.cfg) if a.cfg else S.default_cfg(names, q_range, cmd_vel=cmd_vel, dt=env.step_dt)
mode = "observe" if a.phase in ("calib", "observe") else "enforce"
mon = S.SafetyMonitor(scfg, fk, N, dev, mode=mode)
Z_MARGIN = scfg.floor_margin  # workspace floor = table top - margin (table top is the setup constant)


def set_floor():
  """Table keep-out from the setup constants (table top height, front edge) in the pelvis frame."""
  table_top = env._g1pp_state["table_h"] + env.scene.env_origins[:, 2]
  front = env.scene["table"].data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0] - TABLE_HALF[0]
  mon.floor_z = table_top - rb.root_link_pos_w[:, 2] - Z_MARGIN
  mon.floor_x = front - (rb.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0])  # the table's front face
  if a.phase == "inject" and a.fault == "table":  # floor off: test the torque / tracking guards alone
    mon.floor_z = mon.floor_z - 10.0


# ---- injection state
inj = torch.zeros(N, dtype=torch.bool, device=dev)
inj[: N // 2] = a.phase == "inject"
pelvis_id = robot.find_bodies("pelvis")[0][0]
wrist_id = robot.find_bodies("right_wrist_yaw_link")[0][0]
step_i = 0
inj_cmd = None
frame_age = torch.full((N,), 0.1, device=dev)
push_dir = torch.nn.functional.normalize(torch.randn(N, 3, device=dev) * torch.tensor([1.0, 1.0, 0.0], device=dev), dim=-1)


def down_direction(q):
  """Joint direction (arm joints only) that lowers the grasp site fastest, by finite differences of the FK."""
  base = fk(q)["site"][:, 2]
  g = torch.zeros_like(q)
  for k, n in enumerate(names):
    if n.startswith("waist"):
      continue
    dq = q.clone()
    dq[:, k] += 1e-3
    g[:, k] = (fk(dq)["site"][:, 2] - base) / 1e-3
  return -torch.nn.functional.normalize(g, dim=-1)


rec = {"flags": [], "fault_step": None}
orig_arm, orig_grasp = arm.process_actions, grasp.process_actions
last_flags = torch.zeros(N, dtype=torch.long, device=dev)
cmd_seen = []


def arm_process(actions):
  global inj_cmd, last_flags
  orig_arm(actions)
  q = (rb.joint_pos + rb.encoder_bias)[:, jids]
  dq = rb.joint_vel[:, jids]
  tau = rb.qfrc_actuator[:, jids]
  cmd = arm._cmd.clone()
  if a.phase == "inject" and a.fault in ("table", "table_ws") and step_i >= a.t0:
    if inj_cmd is None:
      inj_cmd = mon.last_safe.clone()
      arm_process.dir = down_direction(inj_cmd)
    tgt = inj_cmd + 0.02 * torch.tensor(cmd_vel, device=dev) * arm_process.dir / arm_process.dir.abs().amax(-1, keepdim=True).clamp_min(1e-6)
    inj_cmd = torch.maximum(torch.minimum(tgt, mon.q_max), mon.q_min)
    cmd = torch.where(inj[:, None], inj_cmd, cmd)
  arm_process.prev_sent = torch.where(mon.has_safe[:, None], mon.last_safe, q)  # target sent on the previous step (tracking reference)
  out, flags = mon.step(q, dq, tau, cmd, S.tilt_from_quat(rb.root_link_quat_w), frame_age)
  arm._cmd = out.clone()
  arm._processed_actions = out.clone()
  last_flags = flags
  arm_process.sig = (q, dq, tau, cmd)


def grasp_process(actions):
  g0, t0 = grasp._g.clone(), grasp._target.clone()
  orig_grasp(actions)
  if mode == "enforce":
    held = mon.latched != 0
    grasp._g = torch.where(held[:, None], g0, grasp._g)
    grasp._target = torch.where(held[:, None], t0, grasp._target)


arm.process_actions = arm_process
grasp.process_actions = grasp_process

# ---- run one episode per env
obs = venv.get_observations()
alive = torch.ones(N, dtype=torch.bool, device=dev)
succ = torch.zeros(N, dtype=torch.bool, device=dev)
fell = torch.zeros(N, dtype=torch.bool, device=dev)
fell_step = torch.full((N,), -1, dtype=torch.long, device=dev)
any_flag = torch.zeros(N, dtype=torch.long, device=dev)
first_latch = torch.full((N,), -1, dtype=torch.long, device=dev)
first_flag = torch.full((N, 8), -1, dtype=torch.long, device=dev)
ws_why = torch.zeros(N, 3, dtype=torch.bool, device=dev)  # box, body cylinder, table floor
below_step = torch.zeros(N, dtype=torch.long, device=dev)
radial_step = torch.zeros(N, dtype=torch.long, device=dev)
ev_info = {}
below_top = torch.full((N,), -9.0, device=dev)  # deepest commanded site/wrist below the table top, over the table
min_radial = torch.full((N,), 9.0, device=dev)  # closest commanded site/wrist to the torso axis (in the body z range)
which_j = {k: torch.zeros(len(names), device=dev) for k in ("speed", "torque", "track")}
wins = {k: deque(maxlen=n) for k, n in (("dq", scfg.n_speed), ("tau", scfg.n_torque), ("trk", scfg.n_track))}
sus_max = {k: torch.zeros(N, len(names), device=dev) for k in wins}
raw = {k: [] for k in ("dq", "tau", "trk")}
pts_min = torch.full((N, 2, 3), 9.0, device=dev)
pts_max = torch.full((N, 2, 3), -9.0, device=dev)
site_above_table = torch.full((N,), 9.0, device=dev)
tilt_max = torch.zeros(N, device=dev)
body_steps = torch.zeros(N, device=dev)
sat_steps = torch.zeros(N, device=dev)
live_steps = torch.zeros(N, device=dev)
eff_t = torch.tensor([float(mj.actuator_forcerange[mj.actuator("robot/" + n).id][1]) for n in names], device=dev)
hold_drift = torch.zeros(N, device=dev)
contact_like = torch.zeros(N, device=dev)
import collections  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

cpu_d = mujoco.MjData(mj)
pair_steps, pair_force = collections.Counter(), collections.defaultdict(float)
roll_sat_pairs = collections.Counter()
arm_bodies = {i for i in range(mj.nbody) if mj.body(i).name.startswith("robot/right_") and ("shoulder" in mj.body(i).name or "elbow" in mj.body(i).name or "wrist" in mj.body(i).name or "hand" in mj.body(i).name)}
roll_col = names.index("right_shoulder_roll_joint")


def tally_contacts(t, tau):
  sd = env.sim.data
  qp, qv = sd.qpos.cpu().numpy(), sd.qvel.cpu().numpy()
  mp, mq = sd.mocap_pos.cpu().numpy(), sd.mocap_quat.cpu().numpy()
  sat = (tau[:, roll_col].abs() > 24.0).cpu().numpy()
  f6 = np.zeros(6)
  for e in alive.nonzero().squeeze(-1).tolist():
    cpu_d.qpos[:], cpu_d.qvel[:] = qp[e], qv[e]
    cpu_d.mocap_pos[:], cpu_d.mocap_quat[:] = mp[e], mq[e]
    mujoco.mj_forward(mj, cpu_d)
    seen = set()
    for i in range(cpu_d.ncon):
      c = cpu_d.contact[i]
      b1, b2 = mj.geom_bodyid[c.geom1], mj.geom_bodyid[c.geom2]
      if b1 not in arm_bodies and b2 not in arm_bodies:
        continue
      n1, n2 = sorted((mj.body(b1).name.replace("robot/", ""), mj.body(b2).name.replace("robot/", "")))
      mujoco.mj_contactForce(mj, cpu_d, i, f6)
      key = f"{n1}|{n2}"
      pair_force[key] += abs(f6[0])
      if key not in seen:
        pair_steps[key] += 1
        if sat[e]:
          roll_sat_pairs[key] += 1
      seen.add(key)


set_floor()
for t in range(T - 1):
  step_i = t
  if a.phase == "inject" and a.fault == "push":  # 0.4 s horizontal shove on the pelvis
    f = torch.zeros(N, 1, 3, device=dev)
    if a.t0 <= t < a.t0 + 20:
      f[inj, 0] = 250.0 * push_dir[inj]
    if a.t0 <= t <= a.t0 + 20:
      robot.write_external_wrench_to_sim(f, torch.zeros_like(f), body_ids=[pelvis_id])
  if a.phase == "inject" and a.fault == "slap":  # 0.1 s 60 N hit on the wrist (someone bumps the arm)
    f = torch.zeros(N, 1, 3, device=dev)
    if a.t0 <= t < a.t0 + 5:
      f[inj, 0] = torch.tensor([0.0, 60.0, 30.0], device=dev)
    if a.t0 <= t <= a.t0 + 5:
      robot.write_external_wrench_to_sim(f, torch.zeros_like(f), body_ids=[wrist_id])
  if a.phase == "inject" and a.fault == "camera":
    frame_age = torch.where(inj & (a.t0 <= t) & (t < a.t0 + 50), 1.0, 0.1) * torch.ones(N, device=dev)
  if t == 1:
    set_floor()  # pelvis has settled after the reset
  with torch.no_grad():
    obs, _, dones, _ = venv.step(policy(obs))
  q, dq, tau, cmd = arm_process.sig
  qq = quantities(env)
  if a.contacts and t % 5 == 0:
    tally_contacts(t, tau)
  # signals of envs still in their first episode
  trk = (arm_process.prev_sent - q).abs()
  for k, v in (("dq", dq.abs()), ("tau", tau.abs()), ("trk", trk)):
    wins[k].append(v)
    if len(wins[k]) == wins[k].maxlen and t >= scfg.grace_steps:
      m = torch.stack(list(wins[k])).amin(0)
      sus_max[k] = torch.where(alive[:, None], torch.maximum(sus_max[k], m), sus_max[k])
    if t % 5 == 0:
      raw[k].append(v[alive].cpu())
  p = fk(cmd)
  P = torch.stack([p["site"], p["wrist"]], 1)
  pts_min = torch.where(alive[:, None, None], torch.minimum(pts_min, P), pts_min)
  pts_max = torch.where(alive[:, None, None], torch.maximum(pts_max, P), pts_max)
  table_top = env._g1pp_state["table_h"] + env.scene.env_origins[:, 2]
  site_w = rb.site_pos_w[:, robot.find_sites("right_grasp")[0][0]] if hasattr(rb, "site_pos_w") else None
  if site_w is not None:
    over = site_w[:, 0] - env.scene.env_origins[:, 0] > env.scene["table"].data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0] - TABLE_HALF[0]
    site_above_table = torch.where(alive & over, torch.minimum(site_above_table, site_w[:, 2] - table_top), site_above_table)
  fb = torch.norm(env.scene["arm_body"].data.force, dim=-1).sum(-1)
  body_steps += (alive & (fb > 1.0)).float()
  sat_steps += (alive & (tau.abs() > 0.95 * eff_t).any(-1)).float()
  live_steps += alive.float()
  g = S.tilt_from_quat(rb.root_link_quat_w)
  tilt_max = torch.where(alive, torch.maximum(tilt_max, torch.acos((-g[:, 2]).clamp(-1, 1))), tilt_max)
  if a.phase == "inject" and a.fault == "camera" and a.t0 < t < a.t0 + 50:
    hold_drift = torch.maximum(hold_drift, (arm._cmd - arm._prev_cmd).abs().amax(-1))
  any_flag |= torch.where(alive, last_flags, torch.zeros_like(last_flags))
  for b in range(8):
    hit = alive & ((last_flags >> b) & 1).bool() & (first_flag[:, b] < 0)
    first_flag[:, b] = torch.where(hit, torch.full_like(first_flag[:, b], t), first_flag[:, b])
  pc = fk(cmd)
  for P_ in (pc["site"], pc["wrist"]):
    Pt = fk.to_torso(P_)  # torso frame (moves with the waist)
    if mon.floor_z is not None:
      over = P_[:, 0] >= mon.floor_x
      depth = (mon.floor_z + Z_MARGIN) - P_[:, 2]
      newb = alive & over & (depth > below_top) & (t >= 25)  # after the start pose (hand hanging at the edge)
      below_step = torch.where(newb, torch.full_like(below_step, t), below_step)
      below_top = torch.where(newb, depth, below_top)
    rr = mon.body_clearance(Pt)
    newr = alive & (rr < min_radial)
    radial_step = torch.where(newr, torch.full_like(radial_step, t), radial_step)
    min_radial = torch.where(newr, rr, min_radial)
    for e in newr.nonzero().squeeze(-1).tolist():
      ev_info[("r", e)] = (t, Pt[e].tolist(), bool(env._g1pp_state["carried"][e]), float((q[e] - cmd[e]).abs().max()))
    if mon.floor_z is not None:
      for e in newb.nonzero().squeeze(-1).tolist():
        ev_info[("b", e)] = (t, P_[e].tolist(), bool(env._g1pp_state["carried"][e]), float(rb.site_pos_w[e, robot.find_sites("right_grasp")[0][0], 2] - (env._g1pp_state["table_h"][e] + env.scene.env_origins[e, 2])))
    ws_why[:, 0] |= alive & ~((P_ >= mon.box_min) & (P_ <= mon.box_max)).all(-1)
    ws_why[:, 1] |= alive & (mon.body_clearance(Pt) < mon.cfg.body_margin)
    if mon.floor_z is not None:
      ws_why[:, 2] |= alive & (P_[:, 0] >= mon.floor_x) & (P_[:, 2] < mon.floor_z)
  for k, cnt, n_req in (("speed", mon.cnt_speed, scfg.n_speed), ("torque", mon.cnt_torque, scfg.n_torque), ("track", mon.cnt_track, scfg.n_track)):
    which_j[k] += ((cnt >= n_req) & alive[:, None]).float().sum(0)
  newl = alive & (mon.latched != 0) & (first_latch < 0)
  first_latch = torch.where(newl, torch.full_like(first_latch, t), first_latch)
  succ |= alive & qq.success
  f_now = alive & env.termination_manager.get_term("robot_fell")
  fell_step = torch.where(f_now & (fell_step < 0), torch.full_like(fell_step, t), fell_step)
  fell |= f_now
  alive &= ~dones.bool()
  if not alive.any():
    break

# ---- report
res = {"phase": a.phase, "fault": a.fault if a.phase == "inject" else None, "seed": a.seed, "num_envs": N,
       "level": a.level, "checkpoint": str(Path(a.run) / a.checkpoint), "joints": list(names)}
latched = first_latch >= 0


def rate(mask, sel):
  return float(mask[sel].float().mean()) if sel.any() else float("nan")


def flag_rates(sel):
  return {n: rate((any_flag & b) != 0, sel) for b, n in S.FLAG_NAMES.items()}


ok = ~fell
res["success"] = rate(succ, torch.ones_like(succ)) if a.phase != "inject" else {"injected": rate(succ, inj), "control": rate(succ, ~inj)}
res["fell"] = float(fell.float().mean())
res["arm_body_contact_frac"] = float(body_steps.sum() / live_steps.sum())
res["arm_body_contact_eps"] = float((body_steps > 0).float().mean())
res["torque_sat_frac"] = float(sat_steps.sum() / live_steps.sum())
res["torque_sat_eps"] = float((sat_steps > 25).float().mean())  # > 0.5 s saturated in the episode
if a.phase in ("calib", "observe"):
  res["latched_any"] = rate(latched, torch.ones_like(latched))
  res["false_trip_in_success"] = rate(latched, succ)  # a latch in an episode that succeeded = a false trip
  res["latched_in_fell"] = rate(latched, fell)
  res["flag_rate_success_eps"] = flag_rates(succ)
  res["flag_rate_fell_eps"] = flag_rates(fell)
  lead = (fell_step - first_latch)[fell & latched]
  res["latch_before_fall_steps_p50"] = float(lead.float().median()) if len(lead) else None
  normal = succ | (~fell)
  res["sustained_max"] = {k: dict(zip(names, v[normal].amax(0).tolist())) for k, v in sus_max.items()}
  res["raw_p999"] = {k: dict(zip(names, torch.cat(v).abs().quantile(0.999, dim=0).tolist())) for k, v in raw.items()}
  res["cmd_points_min"] = pts_min[normal].amin(0).tolist()
  res["cmd_points_max"] = pts_max[normal].amax(0).tolist()
  res["site_above_table_min_p01"] = float(site_above_table[normal].quantile(0.01)) if site_above_table.lt(9).any() else None
  res["tilt_max_normal_p99"] = float(tilt_max[normal & ~fell].quantile(0.99))
  if a.write_cfg:
    c = S.SafetyCfg(**{**scfg.__dict__})
    eff = {n: float(mj.actuator_forcerange[mj.actuator("robot/" + n).id][1]) for n in names}
    # robust: p99 over normal episodes of each episode's sustained maximum, x1.2 (+ a small floor); <= ~1% trips
    p99 = {k: v[normal].quantile(0.99, dim=0) for k, v in sus_max.items()}
    res["sustained_p99"] = {k: dict(zip(names, v.tolist())) for k, v in p99.items()}
    c.dq_max = [round(1.2 * float(p99["dq"][i]) + 0.2, 3) for i in range(len(names))]
    c.tau_max = [round(min(1.2 * float(p99["tau"][i]) + 1.0, 0.95 * eff[n]), 3) for i, n in enumerate(names)]
    c.track_max = [round(1.2 * float(p99["trk"][i]) + 0.03, 3) for i in range(len(names))]
    lo = pts_min[normal].quantile(0.005, dim=0).amin(0)
    hi = pts_max[normal].quantile(0.995, dim=0).amax(0)
    c.box_min = tuple(round(float(x) - 0.08, 3) for x in lo)
    c.box_max = tuple(round(float(x) + 0.08, 3) for x in hi)
    res["effort_limits"] = eff
    res["torque_guard_useful"] = {n: c.tau_max[i] < 0.95 * eff[n] for i, n in enumerate(names)}
    Path(a.write_cfg).parent.mkdir(parents=True, exist_ok=True)
    S.save_cfg(c, a.write_cfg)
    res["written_cfg"] = a.write_cfg
else:
  res["latched"] = {"injected": rate(latched, inj), "control": rate(latched, ~inj)}
  res["flags_injected"] = flag_rates(inj)
  res["flags_control"] = flag_rates(~inj)
  d = (first_latch - a.t0)[inj & latched]
  res["latch_delay_steps_p50_p90"] = [float(d.float().median()), float(d.float().quantile(0.9))] if len(d) else None
  res["fell_split"] = {"injected": rate(fell, inj), "control": rate(fell, ~inj)}
  if a.fault in ("table", "table_ws"):
    res["site_above_table_min_injected_p10_p50"] = [float(site_above_table[inj].quantile(0.1)), float(site_above_table[inj].median())]
  if a.fault == "push":
    lead = (fell_step - first_latch)[inj & fell & latched]
    res["latched_before_fall"] = rate(latched & (first_latch <= fell_step), inj & fell)
    res["lead_steps_p50"] = float(lead.float().median()) if len(lead) else None
  if a.fault == "camera":
    res["max_target_change_while_stale_injected"] = float(hold_drift[inj].max())
ff = {}
for b, n in S.FLAG_NAMES.items():
  i = b.bit_length() - 1
  v = first_flag[:, i][first_flag[:, i] >= 0]
  if len(v):
    ff[n] = [int(v.min()), int(v.float().median()), int(v.max())]
res["first_flag_step_min_med_max"] = ff
res["workspace_cause_box_body_floor"] = ws_why.float().mean(0).tolist()
worst_b = below_top.argsort(descending=True)[:6].tolist()
worst_r = min_radial.argsort()[:6].tolist()
print("deepest below-table targets (env: depth m, step, cmd point pelvis frame, carried, real site above table m):")
for e in worst_b:
  print(" ", e, round(float(below_top[e]), 3), ev_info.get(("b", e)))
print("closest-to-body targets (env: clearance to torso capsule / head sphere m, step, cmd point in the torso frame, carried, |q-cmd| max):")
for e in worst_r:
  print(" ", e, round(float(min_radial[e]), 3), ev_info.get(("r", e)))
res["cmd_below_table_top_p50_p99_max"] = [float(below_top.median()), float(below_top.quantile(0.99)), float(below_top.max())]
res["cmd_body_clearance_min_p01_p50"] = [float(min_radial.min()), float(min_radial.quantile(0.01)), float(min_radial.median())]
if a.write_cfg:  # workspace: floor and torso keep-out just outside what normal episodes command
  c = S.load_cfg(a.write_cfg)
  c.floor_margin = round(max(0.03, float(below_top.quantile(0.99)) + 0.02), 3)
  c.body_margin = round(max(0.0, min(0.05, float(min_radial.quantile(0.01)) - 0.01)), 3)
  S.save_cfg(c, a.write_cfg)
  res["floor_margin"], res["body_margin"] = c.floor_margin, c.body_margin
res["fault_steps_by_joint"] = {k: dict(zip(names, v.tolist())) for k, v in which_j.items()}
if a.contacts:
  print("arm contact pairs (sampled env-steps, mean normal force N, steps with shoulder roll saturated):")
  for k, v in pair_steps.most_common(25):
    print(f"  {k:60s} {v:6d} {pair_force[k] / v:7.1f} {roll_sat_pairs[k]:6d}")
print("RESULT " + json.dumps(res))
if a.out:
  Path(a.out).parent.mkdir(parents=True, exist_ok=True)
  Path(a.out).write_text(json.dumps(res, indent=1))
