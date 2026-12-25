from mjlab.tasks.registry import register_mjlab_task

from g1pp.tasks.pick_place.rl_cfg import ppo_runner_cfg_gru

from .env_cfg import make_env_cfg
from .search import make_search_env_cfg
from .stop import make_stop_env_cfg


def approach_runner_cfg():
  """PPO with a GRU actor (it must remember the panel when it is out of view); the critic sees the true pose error."""
  cfg = ppo_runner_cfg_gru()
  cfg.actor.distribution_cfg = {"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"}
  cfg.experiment_name = "g1_approach"
  cfg.max_iterations = 3_000
  cfg.save_interval = 100
  cfg.algorithm.gamma = 0.995  # a walk takes seconds: look further ahead than the hand tasks
  cfg.num_steps_per_env = 48
  return cfg


register_mjlab_task(
  task_id="G1-Dex3-WalkToSwitch-Cam",
  env_cfg=make_env_cfg(),
  play_env_cfg=make_env_cfg(play=True, num_envs=16),
  rl_cfg=approach_runner_cfg(),
)


def approach_stop_runner_cfg():
  """Step 54: the same, plus the learned decision to stop and start working."""
  cfg = approach_runner_cfg()
  cfg.experiment_name = "g1_approach_stop"
  cfg.max_iterations = 2_000
  return cfg


register_mjlab_task(
  task_id="G1-Dex3-WalkToSwitch-Stop-Cam",
  env_cfg=make_stop_env_cfg(),
  play_env_cfg=make_stop_env_cfg(play=True, num_envs=16),
  rl_cfg=approach_stop_runner_cfg(),
)


def approach_search_runner_cfg():
  """Step 56: the walk learns to look for the panel; the exploration noise may not collapse."""
  cfg = approach_runner_cfg()
  cfg.actor.distribution_cfg = {**cfg.actor.distribution_cfg, "std_range": (0.15, 1.0)}
  cfg.experiment_name = "g1_approach_search"
  cfg.max_iterations = 2_000
  return cfg


register_mjlab_task(
  task_id="G1-Dex3-WalkToSwitch-Search-Cam",
  env_cfg=make_search_env_cfg(),
  play_env_cfg=make_search_env_cfg(play=True, num_envs=16),
  rl_cfg=approach_search_runner_cfg(),
)
