from mjlab.tasks.registry import register_mjlab_task

from g1pp.tasks.pick_place.rl_cfg import ppo_runner_cfg

from .env_cfg import make_env_cfg


def switch_runner_cfg():
  """The pick-and-place PPO settings (asymmetric actor-critic)."""
  cfg = ppo_runner_cfg()
  cfg.experiment_name = "g1_switch"
  cfg.max_iterations = 6_000
  return cfg


register_mjlab_task(
  task_id="G1-Dex3-Switch-Cam",
  env_cfg=make_env_cfg(),
  play_env_cfg=make_env_cfg(play=True, num_envs=16),
  rl_cfg=switch_runner_cfg(),
)

def make_learned_legs_cfg(play: bool = False, num_envs: int = 4096):
  """The same task with the learned standing policy on the legs (see switch/legs.py)."""
  from g1pp.tasks.switch.legs import with_learned_legs
  return with_learned_legs(make_env_cfg(play=play, num_envs=num_envs), play=play)


def switch_legs_runner_cfg():
  """Fine-tuning from the emulated-legs policy: small steps, its own log folder."""
  cfg = switch_runner_cfg()
  cfg.experiment_name = "g1_switch_legs"
  cfg.max_iterations = 3_000
  cfg.save_interval = 100
  return cfg


register_mjlab_task(
  task_id="G1-Dex3-Switch-Legs-Cam",
  env_cfg=make_learned_legs_cfg(),
  play_env_cfg=make_learned_legs_cfg(play=True, num_envs=16),
  rl_cfg=switch_legs_runner_cfg(),
)
