from mjlab.tasks.registry import register_mjlab_task

from .backflip_arc_env_cfg import (
    dog27_backflip_arc_env_cfg,
    dog27_backflip_arc_runner_cfg,
)
from .backflip_arc_idle_env_cfg import (
    ArcIdleRunner,
    dog27_backflip_arc_idle_env_cfg,
    dog27_backflip_arc_idle_runner_cfg,
)
from .backflip_clean_env_cfg import CleanRunner

register_mjlab_task(
    task_id="Dog27-Backflip-Arc",
    env_cfg=dog27_backflip_arc_env_cfg(),
    play_env_cfg=dog27_backflip_arc_env_cfg(play=True),
    rl_cfg=dog27_backflip_arc_runner_cfg(),
    runner_cls=CleanRunner,
)

register_mjlab_task(
    task_id="Dog27-Backflip-Arc-Idle",
    env_cfg=dog27_backflip_arc_idle_env_cfg(),
    play_env_cfg=dog27_backflip_arc_idle_env_cfg(play=True),
    rl_cfg=dog27_backflip_arc_idle_runner_cfg(),
    runner_cls=ArcIdleRunner,
)
