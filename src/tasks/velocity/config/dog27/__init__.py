"""Dog27 blind velocity tasks."""

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  dog27_flat_blind_env_cfg,
  dog27_rough_blind_env_cfg,
)
from .rl_cfg import dog27_blind_ppo_runner_cfg, dog27_posture_ppo_runner_cfg
from .posture_env_cfg import dog27_flat_posture_env_cfg
from .bridge_env_cfg import dog27_narrow_bridge_env_cfg, dog27_narrow_bridge_ppo_runner_cfg
from .narrow_velocity_env_cfg import dog27_narrow_velocity_env_cfg, dog27_narrow_velocity_ppo_runner_cfg

from .high_wall_env_cfg import dog27_high_wall_env_cfg, dog27_high_wall_ppo_runner_cfg

register_mjlab_task(
  task_id="Dog27-High-Wall",
  env_cfg=dog27_high_wall_env_cfg(),
  play_env_cfg=dog27_high_wall_env_cfg(play=True),
  rl_cfg=dog27_high_wall_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-Narrow-Velocity",
  env_cfg=dog27_narrow_velocity_env_cfg(),
  play_env_cfg=dog27_narrow_velocity_env_cfg(play=True),
  rl_cfg=dog27_narrow_velocity_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-Narrow-Bridge",
  env_cfg=dog27_narrow_bridge_env_cfg(),
  play_env_cfg=dog27_narrow_bridge_env_cfg(play=True),
  rl_cfg=dog27_narrow_bridge_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


register_mjlab_task(
  task_id="Dog27-Rough-Blind",
  env_cfg=dog27_rough_blind_env_cfg(),
  play_env_cfg=dog27_rough_blind_env_cfg(play=True),
  rl_cfg=dog27_blind_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-Flat-Posture",
  env_cfg=dog27_flat_posture_env_cfg(),
  play_env_cfg=dog27_flat_posture_env_cfg(play=True),
  rl_cfg=dog27_posture_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-Flat-Blind",
  env_cfg=dog27_flat_blind_env_cfg(),
  play_env_cfg=dog27_flat_blind_env_cfg(play=True),
  rl_cfg=dog27_blind_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
