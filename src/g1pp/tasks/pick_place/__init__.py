from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import make_env_cfg
from .rl_cfg import ppo_runner_cfg, ppo_runner_cfg_gru

register_mjlab_task(
  task_id="G1-Dex3-PickPlace-Cam",
  env_cfg=make_env_cfg(),
  play_env_cfg=make_env_cfg(play=True, num_envs=16),
  rl_cfg=ppo_runner_cfg(),
)


# v15: + penalties on right-arm contact with the robot's own body and on arm torques near the limit (NOTES 2f)
register_mjlab_task(
  task_id="G1-Dex3-PickPlace-Cam-BodySafe",
  env_cfg=make_env_cfg(body_safety=1.0),
  play_env_cfg=make_env_cfg(play=True, num_envs=16, body_safety=1.0),
  rl_cfg=ppo_runner_cfg(),
)


# v17: realism stage 1 (camera AE lag / blur / depth warp, blocks + cylinders, plate size, mid-carry slips; NOTES 2g)
register_mjlab_task(
  task_id="G1-Dex3-PickPlace-Cam-V17",
  env_cfg=make_env_cfg(body_safety=1.0, realism=True),
  play_env_cfg=make_env_cfg(play=True, num_envs=16, body_safety=1.0, realism=True),
  rl_cfg=ppo_runner_cfg(),
)


# v18: v17 world + secure-grasp penalties (close only when the object is deep in the hand; no slip during the lift)
register_mjlab_task(
  task_id="G1-Dex3-PickPlace-Cam-V18",
  env_cfg=make_env_cfg(body_safety=1.0, realism=True, secure_grasp=1.0),
  play_env_cfg=make_env_cfg(play=True, num_envs=16, body_safety=1.0, realism=True, secure_grasp=1.0),
  rl_cfg=ppo_runner_cfg(),
)


# stage 4 (memory): v17 world, GRU actor (same 63 real-sensor inputs), started from scripts/dev/distill_gru.py
register_mjlab_task(
  task_id="G1-Dex3-PickPlace-Cam-V17-GRU",
  env_cfg=make_env_cfg(body_safety=1.0, realism=True),
  play_env_cfg=make_env_cfg(play=True, num_envs=16, body_safety=1.0, realism=True),
  rl_cfg=ppo_runner_cfg_gru(),
)

# stage 4b: same, with wider arm / hand dynamics randomisation (the GRU's Isaac gap is in reach and release)
register_mjlab_task(
  task_id="G1-Dex3-PickPlace-Cam-V17-GRU-DR",
  env_cfg=make_env_cfg(body_safety=1.0, realism=True, dyn_dr=True),
  play_env_cfg=make_env_cfg(play=True, num_envs=16, body_safety=1.0, realism=True, dyn_dr=True),
  rl_cfg=ppo_runner_cfg_gru(),
)


# v19 (Step 30 Phase 2, NOTES step30-p2): v17 world + reward-only topple penalties, 50 % cylinders. a = topple + contact
# height, b = topple only (ablation). Resumed from a copy of v17b model_5400 (v17b itself stays frozen).
register_mjlab_task(
  task_id="G1-Dex3-PickPlace-Cam-V19a",
  env_cfg=make_env_cfg(body_safety=1.0, realism=True, topple=1.0, topple_contact=1.0, p_cylinder=0.5),
  play_env_cfg=make_env_cfg(play=True, num_envs=16, body_safety=1.0, realism=True, topple=1.0, topple_contact=1.0,
                            p_cylinder=0.5),
  rl_cfg=ppo_runner_cfg(),
)
register_mjlab_task(
  task_id="G1-Dex3-PickPlace-Cam-V19b",
  env_cfg=make_env_cfg(body_safety=1.0, realism=True, topple=1.0, p_cylinder=0.5),
  play_env_cfg=make_env_cfg(play=True, num_envs=16, body_safety=1.0, realism=True, topple=1.0, p_cylinder=0.5),
  rl_cfg=ppo_runner_cfg(),
)


# v20 (NOTES step43): v17 world + "stands as it was found" success + tipping penalties (rewards only); b also gets the
# 30 camera shape inputs. Fine-tuned from a copy of v17b model_5400 (frozen).
for _name, _shape in (("V20a", False), ("V20b", True)):
  _kw = dict(body_safety=1.0, realism=True, topple=1.0, tilt_held=1.0, keep_orient=0.35, shape_obs=_shape)
  register_mjlab_task(
    task_id=f"G1-Dex3-PickPlace-Cam-{_name}",
    env_cfg=make_env_cfg(**_kw),
    play_env_cfg=make_env_cfg(play=True, num_envs=16, **_kw),
    rl_cfg=ppo_runner_cfg(),
  )
