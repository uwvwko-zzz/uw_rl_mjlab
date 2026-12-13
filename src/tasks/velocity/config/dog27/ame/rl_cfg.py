from dataclasses import asdict, dataclass

from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from ..locomotion.rl_cfg import dog27_blind_ppo_runner_cfg
from .model import MAP_GROUP


@dataclass
class AmePpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
  use_mixed_precision: bool = True
  """Use BF16 for PPO updates on supported CUDA devices."""
  compile_encoder: bool = True
  """Compile the AME encoder for BF16 PPO updates."""


def dog27_ame_stones_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = dog27_blind_ppo_runner_cfg()
  cfg.experiment_name = "dog27_ame_stones_random"
  cfg.obs_groups = {"actor": ("actor", MAP_GROUP), "critic": ("critic", MAP_GROUP)}
  cfg.actor.class_name = cfg.critic.class_name = (
    "src.tasks.velocity.config.dog27.ame.model:AmeModel"
  )
  cfg.algorithm = AmePpoAlgorithmCfg(**asdict(cfg.algorithm))
  cfg.algorithm.class_name = "src.tasks.velocity.config.dog27.ame.model:AmePPO"
  cfg.actor.distribution_cfg["init_std"] = 0.4
  return cfg
