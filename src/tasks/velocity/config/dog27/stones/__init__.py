from mjlab.tasks.registry import register_mjlab_task

from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .stones_env_cfg import (
    dog27_rc_stones_env_cfg,
    dog27_rc_stones_student_cfg,
    dog27_rc_stones_teacher_cfg,
    dog27_stones_vision_env_cfg,
    dog27_stones_vision_ppo_runner_cfg,
)
from .stones_runner import RcStonesStudentRunner, StonesVisionRunner

register_mjlab_task(
    task_id="Dog27-Stepping-Stones-Vision",
    env_cfg=dog27_stones_vision_env_cfg(),
    play_env_cfg=dog27_stones_vision_env_cfg(play=True),
    rl_cfg=dog27_stones_vision_ppo_runner_cfg(),
    runner_cls=StonesVisionRunner,
)

register_mjlab_task(
    task_id="Dog27-RC27-Stones-Teacher",
    env_cfg=dog27_rc_stones_env_cfg(teacher=True),
    play_env_cfg=dog27_rc_stones_env_cfg(teacher=True, play=True),
    rl_cfg=dog27_rc_stones_teacher_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="Dog27-RC27-Stones-Student",
    env_cfg=dog27_rc_stones_env_cfg(teacher=False),
    play_env_cfg=dog27_rc_stones_env_cfg(teacher=False, play=True),
    rl_cfg=dog27_rc_stones_student_cfg(),
    runner_cls=RcStonesStudentRunner,
)
