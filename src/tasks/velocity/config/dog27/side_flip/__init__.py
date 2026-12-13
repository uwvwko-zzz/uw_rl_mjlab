from mjlab.tasks.registry import register_mjlab_task

from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .side_flip_env_cfg import (
    dog27_side_flip_aligned_env_cfg,
    dog27_side_flip_aligned_runner_cfg,
    dog27_side_flip_default_idle_env_cfg,
    dog27_side_flip_default_idle_runner_cfg,
    dog27_side_flip_early_heading_env_cfg,
    dog27_side_flip_early_heading_runner_cfg,
    dog27_side_flip_env_cfg,
    dog27_side_flip_runner_cfg,
    dog27_side_flip_stable_env_cfg,
    dog27_side_flip_stable_runner_cfg,
)

register_mjlab_task(
    task_id="Dog27-SideFlip",
    env_cfg=dog27_side_flip_env_cfg(),
    play_env_cfg=dog27_side_flip_env_cfg(play=True),
    rl_cfg=dog27_side_flip_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="Dog27-SideFlip-Stable",
    env_cfg=dog27_side_flip_stable_env_cfg(),
    play_env_cfg=dog27_side_flip_stable_env_cfg(play=True),
    rl_cfg=dog27_side_flip_stable_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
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
    task_id="Dog27-SideFlip-DefaultIdle",
    env_cfg=dog27_side_flip_default_idle_env_cfg(),
    play_env_cfg=dog27_side_flip_default_idle_env_cfg(play=True),
    rl_cfg=dog27_side_flip_default_idle_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
