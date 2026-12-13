from mjlab.tasks.registry import register_mjlab_task

from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfg import dog27_ame_stones_env_cfg
from .rl_cfg import dog27_ame_stones_runner_cfg

register_mjlab_task(
    task_id="Dog27-AME-Stones-Random",
    env_cfg=dog27_ame_stones_env_cfg(),
    play_env_cfg=dog27_ame_stones_env_cfg(play=True),
    rl_cfg=dog27_ame_stones_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
