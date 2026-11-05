from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner
from src.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from .env_cfgs import all_test6_flat_env_cfg
agent = unitree_g1_ppo_runner_cfg()
agent.experiment_name = "all_test6_velocity"
register_mjlab_task(task_id="AllTest6-Flat", env_cfg=all_test6_flat_env_cfg(), play_env_cfg=all_test6_flat_env_cfg(play=True), rl_cfg=agent, runner_cls=VelocityOnPolicyRunner)

simplified_agent = unitree_g1_ppo_runner_cfg()
simplified_agent.experiment_name = "all_test6_simplified_velocity"
register_mjlab_task(
    task_id="AllTest6-Simplified-Flat",
    env_cfg=all_test6_flat_env_cfg(simplified=True),
    play_env_cfg=all_test6_flat_env_cfg(play=True, simplified=True),
    rl_cfg=simplified_agent,
    runner_cls=VelocityOnPolicyRunner,
)

from .env_cfgs import all_test6_stand_walk_env_cfg

for task_id, simplified in (
    ('AllTest6-StandWalk-Flat', False),
    ('AllTest6-StandWalk-Simplified-Flat', True),
):
    stand_agent = unitree_g1_ppo_runner_cfg()
    stand_agent.experiment_name = 'all_test6_stand_walk'
    register_mjlab_task(
        task_id=task_id,
        env_cfg=all_test6_stand_walk_env_cfg(simplified=simplified),
        play_env_cfg=all_test6_stand_walk_env_cfg(play=True, simplified=simplified),
        rl_cfg=stand_agent, runner_cls=VelocityOnPolicyRunner,
    )

from .env_cfgs import all_test6_precision_env_cfg
from src.tasks.velocity.rl.standing_runner import StandingOnPolicyRunner

for task_id, simplified in (
    ('AllTest6-Precision-Flat', False),
    ('AllTest6-Precision-Simplified-Flat', True),
):
    precision_agent = unitree_g1_ppo_runner_cfg()
    precision_agent.experiment_name = 'all_test6_precision'
    precision_agent.actor.class_name = 'src.tasks.velocity.rl.standing_actor:StandingActor'
    precision_agent.actor.distribution_cfg = {
        'class_name':'src.tasks.velocity.rl.standing_actor:StandingGaussian',
        'init_std':.5, 'std_type':'log',
    }
    precision_agent.algorithm.entropy_coef = .002
    register_mjlab_task(
        task_id=task_id, env_cfg=all_test6_precision_env_cfg(simplified=simplified),
        play_env_cfg=all_test6_precision_env_cfg(play=True, simplified=simplified),
        rl_cfg=precision_agent, runner_cls=StandingOnPolicyRunner,
    )

from .env_cfgs import all_test6_zero_command_env_cfg

zero_agent = unitree_g1_ppo_runner_cfg()
zero_agent.experiment_name = 'all_test6_zero_command'
register_mjlab_task(
    task_id='AllTest6-ZeroCommand-Flat',
    env_cfg=all_test6_zero_command_env_cfg(),
    play_env_cfg=all_test6_zero_command_env_cfg(play=True),
    rl_cfg=zero_agent,
    runner_cls=StandingOnPolicyRunner,  # Only adds paired ONNX checkpoint files.
)

from .env_cfgs import all_test6_zero_bounded_env_cfg

bounded_agent = unitree_g1_ppo_runner_cfg()
bounded_agent.experiment_name = 'all_test6_zero_bounded'
register_mjlab_task(
    task_id='AllTest6-ZeroBounded-Flat',
    env_cfg=all_test6_zero_bounded_env_cfg(),
    play_env_cfg=all_test6_zero_bounded_env_cfg(play=True),
    rl_cfg=bounded_agent,
    runner_cls=StandingOnPolicyRunner,
)

from .env_cfgs import all_test6_zero_posture_env_cfg

posture_agent = unitree_g1_ppo_runner_cfg()
posture_agent.experiment_name = 'all_test6_zero_posture'
register_mjlab_task(
    task_id='AllTest6-ZeroPosture-Flat',
    env_cfg=all_test6_zero_posture_env_cfg(),
    play_env_cfg=all_test6_zero_posture_env_cfg(play=True),
    rl_cfg=posture_agent,
    runner_cls=StandingOnPolicyRunner,
)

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
