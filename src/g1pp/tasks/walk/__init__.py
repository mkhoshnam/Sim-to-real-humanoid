from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfg import make_walk_cfg
from .stand_cfg import make_stand_cfg, make_stand_planted_cfg


def _rl_cfg():
  cfg = unitree_g1_ppo_runner_cfg()
  cfg.experiment_name = "g1_walk"
  cfg.logger = "tensorboard"
  cfg.max_iterations = 4000
  cfg.save_interval = 200
  return cfg


register_mjlab_task(
  task_id="G1-Dex3-Walk",
  env_cfg=make_walk_cfg(),
  play_env_cfg=make_walk_cfg(play=True),
  rl_cfg=_rl_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


def _stand_rl_cfg():
  cfg = _rl_cfg()
  cfg.max_iterations = 1500
  return cfg


register_mjlab_task(
  task_id="G1-Dex3-Stand",
  env_cfg=make_stand_cfg(),
  play_env_cfg=make_stand_cfg(play=True),
  rl_cfg=_stand_rl_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


register_mjlab_task(
  task_id="G1-Dex3-StandPlanted",
  env_cfg=make_stand_planted_cfg(),
  play_env_cfg=make_stand_planted_cfg(play=True),
  rl_cfg=_stand_rl_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
