"""Unitree TPOUT blind velocity tasks."""

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  tpout_flat_blind_env_cfg,
  tpout_rough_blind_env_cfg,
)
from .rl_cfg import tpout_blind_ppo_runner_cfg


register_mjlab_task(
  task_id="TPOUT-Rough-Blind",
  env_cfg=tpout_rough_blind_env_cfg(),
  play_env_cfg=tpout_rough_blind_env_cfg(play=True),
  rl_cfg=tpout_blind_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="TPOUT-Flat-Blind",
  env_cfg=tpout_flat_blind_env_cfg(),
  play_env_cfg=tpout_flat_blind_env_cfg(play=True),
  rl_cfg=tpout_blind_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .env_cfgs import tpout_stairs_blind_env_cfg
from .rl_cfg import tpout_stairs_ppo_runner_cfg

register_mjlab_task(
  task_id='TPOUT-Stairs-Blind',
  env_cfg=tpout_stairs_blind_env_cfg(),
  play_env_cfg=tpout_stairs_blind_env_cfg(play=True),
  rl_cfg=tpout_stairs_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .env_cfgs import tpout_balanced_blind_env_cfg
from .rl_cfg import tpout_balanced_ppo_runner_cfg

register_mjlab_task(
  task_id='TPOUT-Balanced-Blind',
  env_cfg=tpout_balanced_blind_env_cfg(),
  play_env_cfg=tpout_balanced_blind_env_cfg(play=True),
  rl_cfg=tpout_balanced_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .env_cfgs import tpout_stairs_lateral_env_cfg
from .rl_cfg import tpout_stairs_lateral_runner_cfg

register_mjlab_task(
  task_id='TPOUT-Stairs-Lateral-Blind',
  env_cfg=tpout_stairs_lateral_env_cfg(),
  play_env_cfg=tpout_stairs_lateral_env_cfg(play=True),
  rl_cfg=tpout_stairs_lateral_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .env_cfgs import tpout_multiterrain_env_cfg
from .rl_cfg import tpout_multiterrain_runner_cfg

register_mjlab_task(
  task_id='TPOUT-Multiterrain-Blind',
  env_cfg=tpout_multiterrain_env_cfg(),
  play_env_cfg=tpout_multiterrain_env_cfg(play=True),
  rl_cfg=tpout_multiterrain_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .env_cfgs import tpout_descent_curriculum_env_cfg
from .rl_cfg import tpout_descent_curriculum_runner_cfg

register_mjlab_task(
  task_id='TPOUT-Descent-Curriculum-Blind',
  env_cfg=tpout_descent_curriculum_env_cfg(),
  play_env_cfg=tpout_descent_curriculum_env_cfg(play=True),
  rl_cfg=tpout_descent_curriculum_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
