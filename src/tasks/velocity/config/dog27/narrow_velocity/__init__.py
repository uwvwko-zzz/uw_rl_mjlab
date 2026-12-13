from mjlab.tasks.registry import register_mjlab_task

from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .narrow_velocity_env_cfg import (
    dog27_narrow_velocity_env_cfg,
    dog27_narrow_velocity_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="Dog27-Narrow-Velocity",
    env_cfg=dog27_narrow_velocity_env_cfg(),
    play_env_cfg=dog27_narrow_velocity_env_cfg(play=True),
    rl_cfg=dog27_narrow_velocity_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
