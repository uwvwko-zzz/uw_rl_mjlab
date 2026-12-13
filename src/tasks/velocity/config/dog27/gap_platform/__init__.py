from mjlab.tasks.registry import register_mjlab_task

from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .gap_env_cfg import dog27_gap_teacher_env_cfg, dog27_gap_teacher_runner_cfg
from .obstacle_student_env_cfg import (
    dog27_obstacle_student_env_cfg,
    dog27_obstacle_student_runner_cfg,
)
from .obstacle_student_runner import ObstacleStudentRunner
from .platform_env_cfg import (
    dog27_platform_teacher_env_cfg,
    dog27_platform_teacher_runner_cfg,
)

register_mjlab_task(
    task_id="Dog27-Gap-Teacher",
    env_cfg=dog27_gap_teacher_env_cfg(),
    play_env_cfg=dog27_gap_teacher_env_cfg(play=True),
    rl_cfg=dog27_gap_teacher_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="Dog27-Platform-Teacher",
    env_cfg=dog27_platform_teacher_env_cfg(),
    play_env_cfg=dog27_platform_teacher_env_cfg(play=True),
    rl_cfg=dog27_platform_teacher_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="Dog27-Gap-Platform-Student",
    env_cfg=dog27_obstacle_student_env_cfg(),
    play_env_cfg=dog27_obstacle_student_env_cfg(play=True),
    rl_cfg=dog27_obstacle_student_runner_cfg(),
    runner_cls=ObstacleStudentRunner,
)
