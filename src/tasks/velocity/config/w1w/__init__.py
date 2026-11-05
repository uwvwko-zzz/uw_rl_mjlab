"""Register independent W1W tasks; Go2W checkpoints are not W1W policies."""

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner
from .rl_cfg import w1w_blind_ppo_runner_cfg

from .env_cfgs import w1w_flat_blind_env_cfg, w1w_rough_blind_env_cfg


for task_id, factory in (("W1W-Flat-Blind", w1w_flat_blind_env_cfg),
                         ("W1W-Rough-Blind", w1w_rough_blind_env_cfg)):
    rl_cfg = w1w_blind_ppo_runner_cfg()
    rl_cfg.experiment_name = "w1w_blind_velocity"
    register_mjlab_task(
        task_id=task_id, env_cfg=factory(), play_env_cfg=factory(play=True),
        rl_cfg=rl_cfg, runner_cls=VelocityOnPolicyRunner,
    )
