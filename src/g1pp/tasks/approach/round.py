"""One round with learned parts joined: walk to the panel, then turn the switch (evaluation world, not a training task).

  phase 1  legs: the frozen walking policy, speeds and waist from the steering policy; arm and hand wait at the ready pose
  phase 2  legs: the frozen standing policy; arm, hand and waist from the switch policy
The change from phase 1 to 2 is made by a few lines in ``scripts/eval_round.py`` from robot-side information only
(own speed commands, the panel as the camera sees it, a time limit). That sequencer is hand-written.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import torch
from rsl_rl.modules import MLP, EmpiricalNormalization

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from g1pp.tasks.approach.env_cfg import CAM_H, CAM_W, LAYOUT
from g1pp.tasks.approach.mdp import CMD_HI, CMD_LO, WALK_POLICY, FrozenActor
from g1pp.tasks.approach.stop import smooth_ready
from g1pp.tasks.pick_place import mdp as pp
from g1pp.tasks.pick_place.env_cfg import CAMERA_EXTRA
from g1pp.tasks.switch import mdp as sw
from g1pp.tasks.switch.env_cfg import CAM_FOVY, make_env_cfg as make_switch_cfg
from g1pp.tasks.switch.legs import STAND_POLICY, with_learned_legs
from g1pp.tasks.walk.env_cfg import GAIT_PERIOD, WAIST_JOINTS

N_HAND = 16  # the switch policy's own actions: 9 arm + 7 finger targets
WAIST_RATE = 0.6  # rad/s, as when the steering policy was trained


class FrozenGRUActor(torch.nn.Module):
  """A recurrent actor saved by rsl_rl (input scaling, one GRU layer, MLP head), for inference only."""

  def __init__(self, path: Path, num_envs: int, device):
    super().__init__()
    sd = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
    n_in, hidden = sd["rnn.rnn.weight_ih_l0"].shape[1], sd["rnn.rnn.weight_hh_l0"].shape[1]
    self.norm = EmpiricalNormalization(n_in)
    self.rnn = torch.nn.GRU(n_in, hidden, 1)
    self.mlp = MLP(hidden, sd["mlp.4.weight"].shape[0], (256, 128), "elu")
    self.norm.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("obs_normalizer.")})
    self.rnn.load_state_dict({k.split("rnn.rnn.", 1)[1]: v for k, v in sd.items() if k.startswith("rnn.rnn.")})
    self.mlp.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("mlp.")})
    self.eval().to(device)
    self.h = torch.zeros(1, num_envs, hidden, device=device)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    y, self.h = self.rnn(self.norm(x)[None], self.h)
    return self.mlp(y[0])


@dataclass(kw_only=True)
class RoundLegsActionCfg(ActionTermCfg):
  """The steering policy's 5 values in; walking or standing policy on the legs according to the phase."""

  legs: JointPositionActionCfg
  learned_stop: bool = False  # step 54: the steering policy's sixth output says when to start working

  def build(self, env):
    return RoundLegs(self, env)


class RoundLegs(ActionTerm):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.legs = cfg.legs.build(env)
    self.walk = FrozenActor(WALK_POLICY).to(self.device)
    self.stand = FrozenActor(STAND_POLICY).to(self.device)
    n, dev = self.num_envs, self.device
    names = list(self._entity.joint_names)
    self._waist = torch.tensor([names.index(x) for x in WAIST_JOINTS], device=dev)
    self.lo, self.hi = torch.tensor(CMD_LO, device=dev), torch.tensor(CMD_HI, device=dev)
    self.value = torch.zeros(n, 5, device=dev)
    self.waist = torch.zeros(n, 3, device=dev)  # waist target while walking
    self.working = torch.zeros(n, dtype=torch.bool, device=dev)  # phase 2
    self.leg_action = torch.zeros(n, self.legs.action_dim, device=dev)
    self._raw = torch.zeros(n, self.action_dim, device=dev)
    self.ready = torch.zeros(n, device=dev)
    self.committed = torch.zeros(n, dtype=torch.bool, device=dev)
    self._dt = env.cfg.sim.mujoco.timestep

  @property
  def action_dim(self) -> int:
    return 6 if self.cfg.learned_stop else 5

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  def start_work(self, ids: torch.Tensor) -> None:
    """Phase 2: stop, and let the switch policy take the waist and arm over from where they are."""
    self.working[ids] = True
    self.value[ids, :3] = 0.0
    self._env.action_manager.get_term("arm")._needs_init[ids] = True

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw[:] = actions
    if self.cfg.learned_stop:
      self.ready, self.committed = smooth_ready(self.ready, self.committed, actions[:, 5])
    a = actions[:, :5].clamp(-1.0, 1.0)
    want = torch.where(a >= 0, a * self.hi, -a * self.lo)
    step = 2.0 * self._env.step_dt * (self.hi - self.lo)
    value = self.value + (want - self.value).clamp(-step, step)
    stopped = torch.cat((torch.zeros_like(value[:, :3]), self.value[:, 3:]), dim=1)  # as in training
    value = torch.where(self.committed[:, None], stopped, value)
    self.value = torch.where(self.working[:, None], torch.zeros_like(value), value)
    with torch.no_grad():
      obs = self._env.obs_buf["walk"]
      self.leg_action = torch.where(self.working[:, None], self.stand(obs), self.walk(obs))
    self.legs.process_actions(self.leg_action)

  def apply_actions(self) -> None:
    self.legs.apply_actions()
    goal = torch.zeros_like(self.waist)
    goal[:, 0], goal[:, 2] = self.value[:, 3], self.value[:, 4]
    step = WAIST_RATE * self._dt
    self.waist = torch.where(self.working[:, None], self.waist, self.waist + (goal - self.waist).clamp(-step, step))
    walking = (~self.working).nonzero().flatten()
    if len(walking):  # while walking the waist is the steering policy's (this term runs after "arm")
      bias = self._entity.data.encoder_bias[walking][:, self._waist]
      self._entity.set_joint_position_target(self.waist[walking] - bias, joint_ids=self._waist, env_ids=walking)

  def reset(self, env_ids=None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.value[ids] = 0.0
    self.waist[ids] = 0.0
    self.working[ids] = False
    self.ready[ids] = 0.0
    self.committed[ids] = False
    self.leg_action[ids] = 0.0
    self._raw[ids] = 0.0
    self.legs.reset(env_ids)


# ---------------------------------------------------------------------------------------------- observations


def _legs(env) -> RoundLegs | None:
  return env.action_manager.get_term("steer") if hasattr(env, "action_manager") else None


def _z(env, n: int) -> torch.Tensor:
  return torch.zeros(env.num_envs, n, device=env.device)


def walk_waist_cmd(env) -> torch.Tensor:
  t = _legs(env)
  if t is None:
    return _z(env, 3)
  arm = env.action_manager.get_term("arm")
  names = list(arm.target_names)
  work = _z(env, 3)
  work[:, 0] = arm._cmd[:, names.index("waist_yaw_joint")]
  work[:, 2] = arm._cmd[:, names.index("waist_pitch_joint")]
  return torch.where(t.working[:, None], work, t.waist)


def walk_clock(env) -> torch.Tensor:
  t = _legs(env)
  if t is None:
    return _z(env, 2)
  a = 2 * torch.pi * ((env.episode_length_buf * env.step_dt / GAIT_PERIOD) % 1.0)
  moving = t.value[:, :3].norm(dim=1) > 0.08
  return torch.stack((a.sin(), a.cos()), 1) * moving[:, None]


def walk_last_action(env) -> torch.Tensor:
  t = _legs(env)
  return _z(env, 12) if t is None else t.leg_action


def walk_command(env) -> torch.Tensor:
  t = _legs(env)
  return _z(env, 3) if t is None else t.value[:, :3]


def steer_last(env) -> torch.Tensor:
  t = _legs(env)
  return _z(env, 5) if t is None else t.value / torch.maximum(t.hi, -t.lo)


def hand_last_action(env) -> torch.Tensor:
  """The switch policy's own last action (the steering values are not part of it)."""
  if not hasattr(env, "action_manager"):
    return _z(env, N_HAND)
  return env.action_manager.action[:, :N_HAND]


def reset_panel_far(env, env_ids, distance, bearing, facing, height) -> None:
  """World side: move the panel out in front of the robot (runs after the switch task's own reset)."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.long()
  n, dev = len(env_ids), env.device
  u = lambda r: r[0] + (r[1] - r[0]) * torch.rand(n, device=dev)  # noqa: E731
  d, b = u(distance), u(bearing)
  pos = env.scene.env_origins[env_ids] + torch.stack((d * torch.cos(b), d * torch.sin(b), u(height)), dim=-1)
  z = torch.zeros(n, device=dev)
  env.scene["switch"].write_mocap_pose_to_sim(torch.cat((pos, quat_from_euler_xyz(z, z, b + u(facing))), dim=-1),
                                              env_ids=env_ids)


def make_round_cfg(num_envs: int = 256, learned_stop: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = with_learned_legs(make_switch_cfg(num_envs=num_envs))
  # One camera, one picture: at the walking task's 256x144 (the switch policy learned from 160x90 pictures; its input
  # is the measured position and angle, not pixels, so the finer picture only makes that measurement better).
  cfg.scene.sensors = tuple(dataclasses.replace(s, width=CAM_W, height=CAM_H) if s.name == "head_cam" else s
                            for s in cfg.scene.sensors)

  walk = cfg.observations["walk"].terms
  walk["waist_cmd"] = ObservationTermCfg(func=walk_waist_cmd)
  walk["clock"] = ObservationTermCfg(func=walk_clock)
  walk["actions"] = ObservationTermCfg(func=walk_last_action)
  walk["command"] = ObservationTermCfg(func=walk_command)
  cfg.observations["actor"].terms["last_action"] = ObservationTermCfg(func=hand_last_action)
  waist = SceneEntityCfg("robot", joint_names=WAIST_JOINTS)
  cfg.observations["steer"] = ObservationGroupCfg({  # the steering policy's inputs, in its training order
    "imu": ObservationTermCfg(func=pp.imu, params={"add_noise": True}),
    "waist": ObservationTermCfg(func=base_mdp.joint_pos_rel, params={"asset_cfg": waist, "biased": True},
                                noise=Unoise(n_min=-0.01, n_max=0.01)),
    "last": ObservationTermCfg(func=steer_last),
    "clock": ObservationTermCfg(func=walk_clock),
    "switch": ObservationTermCfg(func=sw.switch_estimate, params={
      "sensor_name": "head_cam", "nominal_fovy": CAM_FOVY, "frame_period": 3, "latency_steps": (2, 6),
      "camera_extra": CAMERA_EXTRA, "min_plate": 8, "max_depth": 3.5, "open_px": 0}),
  }, enable_corruption=True)

  legs = cfg.actions.pop("legs").legs
  hold = cfg.actions.pop("hold")
  cfg.actions["steer"] = RoundLegsActionCfg(entity_name="robot", legs=legs, learned_stop=learned_stop)
  cfg.actions["hold"] = hold
  cfg.events["reset_panel_far"] = EventTermCfg(func=reset_panel_far, mode="reset", params=dict(LAYOUT))
  cfg.events.pop("push", None)
  cfg.episode_length_s = 24.0
  return cfg
