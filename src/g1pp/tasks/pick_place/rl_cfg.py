from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"},
    ),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.001,  # v5: 0.005 made the action std keep growing (0.17 -> 0.47)
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=5.0e-4,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="g1_pick_place",
    logger="tensorboard",
    save_interval=200,
    num_steps_per_env=32,
    max_iterations=20_000,
    # Asymmetric actor-critic: the critic also sees privileged state (training-time only).
    obs_groups={"actor": ("actor",), "critic": ("actor", "critic")},
  )


def ppo_runner_cfg_gru(rnn_hidden_dim: int = 256) -> RslRlOnPolicyRunnerCfg:
  """Stage 4 (memory): same PPO settings and critic, recurrent actor (GRU over the same 63 actor inputs, then an MLP
  head). Started from a policy distilled from the MLP candidate (scripts/dev/distill_gru.py)."""
  cfg = ppo_runner_cfg()
  cfg.actor = RslRlModelCfg(
    hidden_dims=(256, 128),
    activation="elu",
    obs_normalization=True,
    distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.15, "std_type": "scalar"},
    rnn_type="gru",
    rnn_hidden_dim=rnn_hidden_dim,
    rnn_num_layers=1,
    class_name="RNNModel",
  )
  return cfg


def runner_cfg_for_checkpoint(path: str) -> RslRlOnPolicyRunnerCfg:
  """The runner config matching a saved checkpoint (MLP or GRU actor): lets the evaluators load either."""
  import torch  # noqa: PLC0415

  sd = torch.load(path, map_location="cpu", weights_only=False)
  actor = sd.get("actor_state_dict", {})
  if any(k.startswith("rnn.") for k in actor):
    return ppo_runner_cfg_gru(int(actor["rnn.rnn.weight_hh_l0"].shape[1]))
  return ppo_runner_cfg()
