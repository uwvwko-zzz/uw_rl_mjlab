from mjlab.tasks.registry import register_mjlab_task
from .env_cfg import dog27_runjump_env_cfg
from .rl_cfg import dog27_runjump_ppo_cfg
from ...runner import JumpRunner

register_mjlab_task(task_id='Dog27-RunJump',env_cfg=dog27_runjump_env_cfg(),
    play_env_cfg=dog27_runjump_env_cfg(play=True),rl_cfg=dog27_runjump_ppo_cfg(),runner_cls=JumpRunner)
