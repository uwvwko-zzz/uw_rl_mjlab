from mjlab.tasks.registry import register_mjlab_task

from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .posture_env_cfg import dog27_flat_posture_env_cfg
from .rl_cfg import dog27_posture_ppo_runner_cfg

register_mjlab_task(
    task_id="Dog27-Flat-Posture",
    env_cfg=dog27_flat_posture_env_cfg(),
    play_env_cfg=dog27_flat_posture_env_cfg(play=True),
    rl_cfg=dog27_posture_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
