"""Step 31A cross-simulator probe (MuJoCo side): posture after the first successful placement, and late falls.

Same scoring as scripts/vla/q24/fall_diag_q31a.py on the Isaac traces. Simulator state (body positions, root pose,
success) is read for scoring only; the policy runs unchanged on its usual observations.
World: v17 realism world (blocks + cylinders), object pusher level 0 (static), slip probability 0 by default, the robot
velocity disturbance event removed (as check_v17.py). One 12 s episode per environment.
Body centroid = unweighted mean of the bodies both simulators share (names), relative to the midpoint of the two ankle roll
links, in the pelvis heading frame (forward, lateral). Writes a JSON summary and an npz with per-episode rows.

  uv run python scripts/dev/post_place_mj.py --run <run dir> --checkpoint model_N.pt --seed 1 --out output/dev/q31a/x.json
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
from g1pp.tasks.pick_place.rl_cfg import runner_cfg_for_checkpoint

ISAAC_BODIES = ['pelvis', 'left_hip_pitch_link', 'right_hip_pitch_link', 'waist_yaw_link', 'left_hip_roll_link',
                'right_hip_roll_link', 'waist_roll_link', 'left_hip_yaw_link', 'right_hip_yaw_link', 'torso_link',
                'left_knee_link', 'right_knee_link', 'left_shoulder_pitch_link', 'right_shoulder_pitch_link',
                'left_ankle_pitch_link', 'right_ankle_pitch_link', 'left_shoulder_roll_link', 'right_shoulder_roll_link',
                'left_ankle_roll_link', 'right_ankle_roll_link', 'left_shoulder_yaw_link', 'right_shoulder_yaw_link',
                'left_elbow_link', 'right_elbow_link', 'left_wrist_roll_link', 'right_wrist_roll_link',
                'left_wrist_pitch_link', 'right_wrist_pitch_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link',
                'left_hand_thumb_0_link', 'left_hand_middle_0_link', 'left_hand_index_0_link', 'right_hand_thumb_0_link',
                'right_hand_middle_0_link', 'right_hand_index_0_link', 'left_hand_thumb_1_link', 'left_hand_middle_1_link',
                'left_hand_index_1_link', 'right_hand_thumb_1_link', 'right_hand_middle_1_link', 'right_hand_index_1_link',
                'left_hand_thumb_2_link', 'right_hand_thumb_2_link']

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--num_envs", type=int, default=256)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--level", type=int, default=0)
ap.add_argument("--slip_p", type=float, default=0.0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.manual_seed(a.seed)
cfg = make_env_cfg(num_envs=a.num_envs, push_level=a.level, body_safety=1.0, realism=True)
cfg.seed = a.seed
cfg.events.pop("push")
cfg.events["reset_pusher"].params["slip_p"] = a.slip_p
env = ManagerBasedRlEnv(cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env)
runner = MjlabOnPolicyRunner(venv, asdict(runner_cfg_for_checkpoint(str(Path(a.run) / a.checkpoint))), device="cuda:0")
runner.load(str(Path(a.run) / a.checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

robot = env.scene["robot"]
names = list(robot.body_names)
common = [n for n in ISAAC_BODIES if n in names]
cid = torch.tensor([names.index(n) for n in common], device=env.device)
la, ra = names.index("left_ankle_roll_link"), names.index("right_ankle_roll_link")
pel, wr = names.index("pelvis"), names.index("right_wrist_yaw_link")
jn = list(robot.joint_names)
wp, sp = jn.index("waist_pitch_joint"), jn.index("right_shoulder_pitch_joint")

N, T, dev = env.num_envs, int(env.max_episode_length), env.device
obs = venv.get_observations()
alive = torch.ones(N, dtype=torch.bool, device=dev)
succ_t = torch.full((N,), -1, dtype=torch.long, device=dev)
fell = torch.zeros(N, dtype=torch.bool, device=dev)
end_t = torch.full((N,), T - 1, dtype=torch.long, device=dev)
kept = torch.zeros(N, dtype=torch.bool, device=dev)
C, WP, SP, TL, WF = (torch.full((T, N), float("nan"), device=dev) for _ in range(5))
for t in range(T):
  with torch.no_grad():
    act = policy(obs)
  # posture of the state the action was computed from (before the step and its possible auto-reset)
  b = robot.data.body_link_pos_w
  feet = 0.5 * (b[:, la, :2] + b[:, ra, :2])
  qw = robot.data.root_link_quat_w
  h = torch.atan2(2 * (qw[:, 0] * qw[:, 3] + qw[:, 1] * qw[:, 2]), 1 - 2 * (qw[:, 2] ** 2 + qw[:, 3] ** 2))
  cen = b[:, cid, :2].mean(1) - feet
  C[t] = torch.where(alive, torch.cos(h) * cen[:, 0] + torch.sin(h) * cen[:, 1], C[t])
  wv = b[:, wr, :2] - b[:, pel, :2]
  WF[t] = torch.where(alive, torch.cos(h) * wv[:, 0] + torch.sin(h) * wv[:, 1], WF[t])
  WP[t] = torch.where(alive, robot.data.joint_pos[:, wp], WP[t])
  SP[t] = torch.where(alive, robot.data.joint_pos[:, sp], SP[t])
  TL[t] = torch.where(alive, torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))), TL[t])
  with torch.no_grad():
    obs, _, dones, _ = venv.step(act)
  q = quantities(env)
  f_now = alive & env.termination_manager.get_term("robot_fell")
  s_now = alive & q.success
  succ_t = torch.where(s_now & (succ_t < 0), torch.full_like(succ_t, t + 1), succ_t)
  fell |= f_now
  d = dones.bool() & alive
  end_t = torch.where(d, torch.full_like(end_t, t), end_t)
  kept = torch.where(d & ~f_now, s_now, kept) if t < T - 1 else torch.where(alive, s_now, kept)
  alive &= ~dones.bool()
# the last step: still-alive environments end with their current success flag (set above at t = T - 1)

C, WP, SP, TL, WF = (x.cpu().numpy() for x in (C, WP, SP, TL, WF))
succ_t, fell, end_t, kept = succ_t.cpu().numpy(), fell.cpu().numpy(), end_t.cpu().numpy(), kept.cpu().numpy()
rows = []
for i in range(N):
  s0 = int(succ_t[i])
  if s0 < 0:
    continue
  e2 = int(end_t[i]) - 25 if fell[i] else int(end_t[i])
  e2 = max(e2, s0 + 1)
  w = slice(s0, min(e2, T))
  rows.append(dict(env=i, s0=s0, end=int(end_t[i]), fell=bool(fell[i]), kept=bool(kept[i]),
                   cen_min=float(np.nanmin(C[w, i]) * 100), cen_mean=float(np.nanmean(C[w, i]) * 100),
                   wp_min=float(np.nanmin(WP[w, i])), sp_min=float(np.nanmin(SP[w, i])),
                   wf_min=float(np.nanmin(WF[w, i]) * 100), tilt_max=float(np.nanmax(TL[w, i]))))
placed = len(rows)
late = [r for r in rows if r["fell"]]
res = {"run": a.run, "checkpoint": a.checkpoint, "seed": a.seed, "num_envs": N, "level": a.level, "slip_p": a.slip_p,
       "common_bodies": len(common), "placed": placed, "fell_after_placing": len(late),
       "fell_total": int(fell.sum()), "kept": int(kept.sum()),
       "median_cen_min_kept": float(np.median([r["cen_min"] for r in rows if not r["fell"]])) if placed else None,
       "median_cen_min_fell": float(np.median([r["cen_min"] for r in late])) if late else None,
       "by_threshold": {str(th): [int(sum(r["cen_min"] < th for r in rows)), int(sum(r["cen_min"] < th and r["fell"] for r in rows))]
                        for th in (2, 0, -2, -4, -6, -8)}}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
np.savez_compressed(Path(a.out).with_suffix(".npz"), rows=json.dumps(rows))
print("RESULT " + json.dumps(res))
