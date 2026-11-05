"""RL configuration for blind Unitree TPOUT velocity tasks."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def tpout_blind_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create a conservative PPO configuration for the 16-DoF TPOUT policy."""
  return RslRlOnPolicyRunnerCfg(
    logger="tensorboard",
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.3,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.002,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=5.0e-4,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=0.5,
    ),
    experiment_name="tpout_blind_velocity",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=10001,
  )


def tpout_stairs_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = tpout_blind_ppo_runner_cfg()
  cfg.experiment_name = 'tpout_stairs_velocity'
  return cfg


def tpout_balanced_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = tpout_stairs_ppo_runner_cfg()
  cfg.experiment_name = 'tpout_balanced_velocity'
  # The .01 entropy experiment drove std from .3 to .73 and collapsed episodes.
  # Keep the original entropy coefficient and bound exploration, not actions.
  cfg.algorithm.entropy_coef = .002
  cfg.actor.distribution_cfg['std_range'] = (.05, .3)
  return cfg


def tpout_stairs_lateral_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg=tpout_stairs_ppo_runner_cfg()
  cfg.experiment_name='tpout_stairs_lateral_velocity'
  return cfg


def tpout_multiterrain_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = tpout_stairs_ppo_runner_cfg()
  cfg.experiment_name = 'tpout_multiterrain_velocity'
  return cfg


def tpout_descent_curriculum_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = tpout_multiterrain_runner_cfg()
  cfg.experiment_name = 'tpout_descent_curriculum_velocity'
  return cfg
