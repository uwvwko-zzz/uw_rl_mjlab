"""YQZ-000 blind velocity tasks."""

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  yqz_000_flat_blind_env_cfg,
  yqz_000_rough_blind_env_cfg,
)
from .rl_cfg import yqz_000_blind_ppo_runner_cfg


register_mjlab_task(
  task_id="YQZ-000-Rough-Blind",
  env_cfg=yqz_000_rough_blind_env_cfg(),
  play_env_cfg=yqz_000_rough_blind_env_cfg(play=True),
  rl_cfg=yqz_000_blind_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="YQZ-000-Flat-Blind",
  env_cfg=yqz_000_flat_blind_env_cfg(),
  play_env_cfg=yqz_000_flat_blind_env_cfg(play=True),
  rl_cfg=yqz_000_blind_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
