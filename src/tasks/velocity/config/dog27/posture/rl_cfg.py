from mjlab.rl import RslRlOnPolicyRunnerCfg

from ..locomotion.rl_cfg import dog27_blind_ppo_runner_cfg


def dog27_posture_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = dog27_blind_ppo_runner_cfg()
  cfg.experiment_name = "dog27_flat_posture"
  return cfg
