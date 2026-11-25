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

from .stones_env_cfg import dog27_stones_vision_env_cfg, dog27_stones_vision_ppo_runner_cfg
from .stones_runner import StonesVisionRunner

register_mjlab_task(
  task_id="Dog27-Stepping-Stones-Vision",
  env_cfg=dog27_stones_vision_env_cfg(),
  play_env_cfg=dog27_stones_vision_env_cfg(play=True),
  rl_cfg=dog27_stones_vision_ppo_runner_cfg(),
  runner_cls=StonesVisionRunner,
)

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

from .stones_env_cfg import (
  dog27_rc_stones_env_cfg, dog27_rc_stones_teacher_cfg, dog27_rc_stones_student_cfg,
)
from .stones_runner import RcStonesStudentRunner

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

from .gap_env_cfg import dog27_gap_teacher_env_cfg, dog27_gap_teacher_runner_cfg

register_mjlab_task(
  task_id="Dog27-Gap-Teacher",
  env_cfg=dog27_gap_teacher_env_cfg(),
  play_env_cfg=dog27_gap_teacher_env_cfg(play=True),
  rl_cfg=dog27_gap_teacher_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .platform_env_cfg import dog27_platform_teacher_env_cfg, dog27_platform_teacher_runner_cfg

register_mjlab_task(
  task_id="Dog27-Platform-Teacher",
  env_cfg=dog27_platform_teacher_env_cfg(),
  play_env_cfg=dog27_platform_teacher_env_cfg(play=True),
  rl_cfg=dog27_platform_teacher_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .obstacle_student_env_cfg import dog27_obstacle_student_env_cfg, dog27_obstacle_student_runner_cfg
from .obstacle_student_runner import ObstacleStudentRunner

register_mjlab_task(
  task_id="Dog27-Gap-Platform-Student",
  env_cfg=dog27_obstacle_student_env_cfg(),
  play_env_cfg=dog27_obstacle_student_env_cfg(play=True),
  rl_cfg=dog27_obstacle_student_runner_cfg(),
  runner_cls=ObstacleStudentRunner,
)

from .recovery_env_cfg import dog27_recovery_env_cfg, dog27_recovery_runner_cfg

register_mjlab_task(
  task_id="Dog27-Recovery",
  env_cfg=dog27_recovery_env_cfg(),
  play_env_cfg=dog27_recovery_env_cfg(play=True),
  rl_cfg=dog27_recovery_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
