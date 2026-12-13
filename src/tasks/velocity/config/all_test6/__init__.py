from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from src.tasks.velocity.rl.standing_runner import StandingOnPolicyRunner

from .env_cfgs import all_test6_zero_posture_scaled_env_cfg

scaled_posture_agent = unitree_g1_ppo_runner_cfg()
scaled_posture_agent.experiment_name = 'all_test6_zero_posture_scaled'
register_mjlab_task(
    task_id='AllTest6-ZeroPostureScaled-Flat',
    env_cfg=all_test6_zero_posture_scaled_env_cfg(),
    play_env_cfg=all_test6_zero_posture_scaled_env_cfg(play=True),
    rl_cfg=scaled_posture_agent,
    runner_cls=StandingOnPolicyRunner,
)
