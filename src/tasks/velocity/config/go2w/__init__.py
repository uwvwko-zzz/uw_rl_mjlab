"""Unitree Go2-W blind velocity tasks."""

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_go2w_flat_blind_env_cfg,
  unitree_go2w_rough_blind_env_cfg,
)
from .rl_cfg import unitree_go2w_blind_ppo_runner_cfg


register_mjlab_task(
  task_id="Unitree-Go2W-Rough-Blind",
  env_cfg=unitree_go2w_rough_blind_env_cfg(),
  play_env_cfg=unitree_go2w_rough_blind_env_cfg(play=True),
  rl_cfg=unitree_go2w_blind_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2W-Flat-Blind",
  env_cfg=unitree_go2w_flat_blind_env_cfg(),
  play_env_cfg=unitree_go2w_flat_blind_env_cfg(play=True),
  rl_cfg=unitree_go2w_blind_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
