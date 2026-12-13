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

from .stones_ame_env_cfg import dog27_ame_stones_env_cfg, dog27_ame_stones_runner_cfg
from .stones_env_cfg import dog27_stones_vision_env_cfg, dog27_stones_vision_ppo_runner_cfg
from .stones_runner import StonesVisionRunner

register_mjlab_task(
  task_id="Dog27-AME-Stones-Random",
  env_cfg=dog27_ame_stones_env_cfg(),
  play_env_cfg=dog27_ame_stones_env_cfg(play=True),
  rl_cfg=dog27_ame_stones_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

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

from .platform_env_cfg import (
  dog27_platform_blind_env_cfg,
  dog27_platform_blind_runner_cfg,
  dog27_platform_teacher_env_cfg,
  dog27_platform_teacher_runner_cfg,
)

register_mjlab_task(
  task_id="Dog27-Platform-Blind",
  env_cfg=dog27_platform_blind_env_cfg(),
  play_env_cfg=dog27_platform_blind_env_cfg(play=True),
  rl_cfg=dog27_platform_blind_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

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

from .backflip_env_cfg import dog27_backflip_env_cfg, dog27_backflip_runner_cfg

register_mjlab_task(
  task_id="Dog27-Backflip",
  env_cfg=dog27_backflip_env_cfg(),
  play_env_cfg=dog27_backflip_env_cfg(play=True),
  rl_cfg=dog27_backflip_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .backflip_reference_env_cfg import dog27_backflip_reference_env_cfg, dog27_backflip_reference_runner_cfg

register_mjlab_task(
  task_id="Dog27-Backflip-Reference",
  env_cfg=dog27_backflip_reference_env_cfg(),
  play_env_cfg=dog27_backflip_reference_env_cfg(play=True),
  rl_cfg=dog27_backflip_reference_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

def _backflip_pitch14_runner_cfg():
  cfg = dog27_backflip_runner_cfg()
  cfg.experiment_name = "dog27_backflip_pitch14"
  cfg.algorithm.learning_rate = 1e-4
  cfg.algorithm.schedule = "fixed"
  return cfg


register_mjlab_task(
  task_id="Dog27-Backflip-Pitch14",
  env_cfg=dog27_backflip_env_cfg(pitch14=True),
  play_env_cfg=dog27_backflip_env_cfg(play=True, pitch14=True),
  rl_cfg=_backflip_pitch14_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .backflip_uw_takeoff_env_cfg import dog27_uw_takeoff_env_cfg, dog27_uw_takeoff_runner_cfg

register_mjlab_task(
  task_id="Dog27-Backflip-UwTakeoff",
  env_cfg=dog27_uw_takeoff_env_cfg(),
  play_env_cfg=dog27_uw_takeoff_env_cfg(play=True),
  rl_cfg=dog27_uw_takeoff_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-Backflip-UwTakeoff-Continue",
  env_cfg=dog27_uw_takeoff_env_cfg(variant="continue"),
  play_env_cfg=dog27_uw_takeoff_env_cfg(play=True, variant="continue"),
  rl_cfg=dog27_uw_takeoff_runner_cfg(variant="continue"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-Backflip-UwTakeoff-From0",
  env_cfg=dog27_uw_takeoff_env_cfg(variant="from0"),
  play_env_cfg=dog27_uw_takeoff_env_cfg(play=True, variant="from0"),
  rl_cfg=dog27_uw_takeoff_runner_cfg(variant="from0"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-Backflip-UwTakeoff-Airborne",
  env_cfg=dog27_uw_takeoff_env_cfg(variant="airborne"),
  play_env_cfg=dog27_uw_takeoff_env_cfg(play=True, variant="airborne"),
  rl_cfg=dog27_uw_takeoff_runner_cfg(variant="airborne"),
  runner_cls=VelocityOnPolicyRunner,
)

from .backflip_mimic_env_cfg import (
  Dog27MimicRunner,
  dog27_backflip_mimic_env_cfg,
  dog27_backflip_mimic_runner_cfg,
)

for task_id in ("dog27_go2w_mimic_backflip", "Dog27-Backflip-Mimic"):
  register_mjlab_task(
    task_id=task_id,
    env_cfg=dog27_backflip_mimic_env_cfg(),
    play_env_cfg=dog27_backflip_mimic_env_cfg(play=True),
    rl_cfg=dog27_backflip_mimic_runner_cfg(),
    runner_cls=Dog27MimicRunner,
  )

from .biped_env_cfg import dog27_biped_env_cfg, dog27_biped_runner_cfg

register_mjlab_task(
  task_id="Dog27-Biped",
  env_cfg=dog27_biped_env_cfg(),
  play_env_cfg=dog27_biped_env_cfg(play=True),
  rl_cfg=dog27_biped_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .greeting_env_cfg import dog27_greeting_env_cfg, dog27_greeting_runner_cfg

register_mjlab_task(
  task_id="Dog27-Greeting",
  env_cfg=dog27_greeting_env_cfg(),
  play_env_cfg=dog27_greeting_env_cfg(play=True),
  rl_cfg=dog27_greeting_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .side_roll_env_cfg import dog27_side_roll_env_cfg, dog27_side_roll_runner_cfg

register_mjlab_task(
  task_id="Dog27-SideRoll",
  env_cfg=dog27_side_roll_env_cfg(),
  play_env_cfg=dog27_side_roll_env_cfg(play=True),
  rl_cfg=dog27_side_roll_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .backflip_ppo_env_cfg import (
  dog27_backflip_ppo_env_cfg, dog27_backflip_ppo_runner_cfg,
  dog27_backflip_tuck_env_cfg, dog27_backflip_tuck_runner_cfg,
)
from .side_flip_balanced_runner import SideFlipBalancedRunner
from .side_flip_env_cfg import (
  dog27_side_flip_aligned_env_cfg,
  dog27_side_flip_aligned_idle_env_cfg,
  dog27_side_flip_aligned_idle_runner_cfg,
  dog27_side_flip_aligned_runner_cfg,
  dog27_side_flip_balanced_env_cfg,
  dog27_side_flip_balanced_runner_cfg,
  dog27_side_flip_default_idle_env_cfg,
  dog27_side_flip_default_idle_runner_cfg,
  dog27_side_flip_early_heading_env_cfg,
  dog27_side_flip_early_heading_runner_cfg,
  dog27_side_flip_env_cfg,
  dog27_side_flip_heading_env_cfg,
  dog27_side_flip_heading_runner_cfg,
  dog27_side_flip_idle_env_cfg,
  dog27_side_flip_idle_runner_cfg,
  dog27_side_flip_runner_cfg,
  dog27_side_flip_stable_env_cfg,
  dog27_side_flip_stable_runner_cfg,
)

register_mjlab_task(
  task_id="Dog27-Backflip-Tuck",
  env_cfg=dog27_backflip_tuck_env_cfg(),
  play_env_cfg=dog27_backflip_tuck_env_cfg(play=True),
  rl_cfg=dog27_backflip_tuck_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-Backflip-PPO",
  env_cfg=dog27_backflip_ppo_env_cfg(),
  play_env_cfg=dog27_backflip_ppo_env_cfg(play=True),
  rl_cfg=dog27_backflip_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-SideFlip",
  env_cfg=dog27_side_flip_env_cfg(),
  play_env_cfg=dog27_side_flip_env_cfg(play=True),
  rl_cfg=dog27_side_flip_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-SideFlip-Boosted",
  env_cfg=dog27_side_flip_env_cfg(boosted=True),
  play_env_cfg=dog27_side_flip_env_cfg(play=True, boosted=True),
  rl_cfg=dog27_side_flip_runner_cfg(boosted=True),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-SideFlip-Idle",
  env_cfg=dog27_side_flip_idle_env_cfg(),
  play_env_cfg=dog27_side_flip_idle_env_cfg(play=True),
  rl_cfg=dog27_side_flip_idle_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-SideFlip-Heading",
  env_cfg=dog27_side_flip_heading_env_cfg(),
  play_env_cfg=dog27_side_flip_heading_env_cfg(play=True),
  rl_cfg=dog27_side_flip_heading_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-SideFlip-Balanced",
  env_cfg=dog27_side_flip_balanced_env_cfg(),
  play_env_cfg=dog27_side_flip_balanced_env_cfg(play=True),
  rl_cfg=dog27_side_flip_balanced_runner_cfg(),
  runner_cls=SideFlipBalancedRunner,
)

register_mjlab_task(
  task_id="Dog27-SideFlip-EarlyHeading",
  env_cfg=dog27_side_flip_early_heading_env_cfg(),
  play_env_cfg=dog27_side_flip_early_heading_env_cfg(play=True),
  rl_cfg=dog27_side_flip_early_heading_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-SideFlip-Aligned",
  env_cfg=dog27_side_flip_aligned_env_cfg(),
  play_env_cfg=dog27_side_flip_aligned_env_cfg(play=True),
  rl_cfg=dog27_side_flip_aligned_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-SideFlip-Aligned-Idle",
  env_cfg=dog27_side_flip_aligned_idle_env_cfg(),
  play_env_cfg=dog27_side_flip_aligned_idle_env_cfg(play=True),
  rl_cfg=dog27_side_flip_aligned_idle_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-SideFlip-DefaultIdle",
  env_cfg=dog27_side_flip_default_idle_env_cfg(),
  play_env_cfg=dog27_side_flip_default_idle_env_cfg(play=True),
  rl_cfg=dog27_side_flip_default_idle_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Dog27-SideFlip-Stable",
  env_cfg=dog27_side_flip_stable_env_cfg(),
  play_env_cfg=dog27_side_flip_stable_env_cfg(play=True),
  rl_cfg=dog27_side_flip_stable_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .backflip_contact_env_cfg import (
  dog27_backflip_contact_env_cfg, dog27_backflip_contact_runner_cfg,
)

register_mjlab_task(
  task_id="Dog27-Backflip-Contact",
  env_cfg=dog27_backflip_contact_env_cfg(),
  play_env_cfg=dog27_backflip_contact_env_cfg(play=True),
  rl_cfg=dog27_backflip_contact_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .backflip_clearance_env_cfg import (
  ClearanceRunner, dog27_backflip_clearance_env_cfg, dog27_backflip_clearance_runner_cfg,
)

register_mjlab_task(
  task_id="Dog27-Backflip-Clearance",
  env_cfg=dog27_backflip_clearance_env_cfg(),
  play_env_cfg=dog27_backflip_clearance_env_cfg(play=True),
  rl_cfg=dog27_backflip_clearance_runner_cfg(),
  runner_cls=ClearanceRunner,
)

from .backflip_fold_env_cfg import dog27_backflip_fold_env_cfg, dog27_backflip_fold_runner_cfg

register_mjlab_task(
  task_id="Dog27-Backflip-Fold",
  env_cfg=dog27_backflip_fold_env_cfg(),
  play_env_cfg=dog27_backflip_fold_env_cfg(play=True),
  rl_cfg=dog27_backflip_fold_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .backflip_clean_env_cfg import CleanRunner, dog27_backflip_clean_env_cfg, dog27_backflip_clean_runner_cfg

register_mjlab_task(
  task_id="Dog27-Backflip-Clean",
  env_cfg=dog27_backflip_clean_env_cfg(),
  play_env_cfg=dog27_backflip_clean_env_cfg(play=True),
  rl_cfg=dog27_backflip_clean_runner_cfg(),
  runner_cls=CleanRunner,
)

from .backflip_arc_env_cfg import dog27_backflip_arc_env_cfg, dog27_backflip_arc_runner_cfg

register_mjlab_task(
  task_id="Dog27-Backflip-Arc",
  env_cfg=dog27_backflip_arc_env_cfg(),
  play_env_cfg=dog27_backflip_arc_env_cfg(play=True),
  rl_cfg=dog27_backflip_arc_runner_cfg(),
  runner_cls=CleanRunner,
)

from .backflip_arc_idle_env_cfg import ArcIdleRunner, dog27_backflip_arc_idle_env_cfg, dog27_backflip_arc_idle_runner_cfg

register_mjlab_task(
  task_id="Dog27-Backflip-Arc-Idle",
  env_cfg=dog27_backflip_arc_idle_env_cfg(),
  play_env_cfg=dog27_backflip_arc_idle_env_cfg(play=True),
  rl_cfg=dog27_backflip_arc_idle_runner_cfg(),
  runner_cls=ArcIdleRunner,
)
