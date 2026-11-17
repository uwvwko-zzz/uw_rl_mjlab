"""Blind narrow stance: commanded velocity and wide steps, no bridge route."""
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from .bridge_env_cfg import dog27_narrow_bridge_env_cfg,dog27_narrow_bridge_ppo_runner_cfg
from .mdp import narrow_velocity as narrow
from .mdp import narrow_bridge as shared


def dog27_narrow_velocity_env_cfg(play=False):
    cfg=dog27_narrow_bridge_env_cfg(play=play)
    cfg.episode_length_s=20.
    cfg.scene.terrain.terrain_generator=TerrainGeneratorCfg(
        size=(12.,12.),num_rows=1 if play else 5,num_cols=2,curriculum=not play,
        color_scheme='none',sub_terrains={
            'flat':narrow.WideStepTerrainCfg(step=False,proportion=.5),
            'wide_step':narrow.WideStepTerrainCfg(proportion=.5,fixed_height=.1 if play else None)})
    cfg.scene.terrain.max_init_terrain_level=0
    cfg.curriculum={} if play else {'step_height':CurriculumTermCfg(func=narrow.height_curriculum)}
    cfg.events['reset_base'].func=narrow.reset_narrow
    cfg.events['reset_base'].params['pose_range']={
        'x':(-.5,.5),'y':(-1.5,1.5),'yaw':(-.15,.15)}
    cfg.commands['twist']=narrow.NarrowVelocityCommandCfg(
        entity_name='robot',resampling_time_range=(3.,6.),heading_command=False,
        ranges=narrow.NarrowVelocityCommandCfg.Ranges(
            lin_vel_x=(-.8,.8),lin_vel_y=(0.,0.),ang_vel_z=(-1.,1.)))
    cfg.observations['critic'].terms.pop('bridge_relative')
    cfg.observations['critic'].terms['wheel_width']=ObservationTermCfg(func=narrow.width_observation)
    cfg.rewards={k:v for k,v in cfg.rewards.items() if not k.startswith('bridge_')}
    cfg.rewards['track_linear_velocity'].weight=2.
    cfg.rewards['track_linear_velocity'].params['std']=.25
    cfg.rewards['track_angular_velocity'].params['std']=.35
    cfg.rewards.update({
        'velocity_error':RewardTermCfg(func=narrow.velocity_error,weight=-.5),
        'yaw_error':RewardTermCfg(func=narrow.yaw_error,weight=-.25),
        'narrow_width':RewardTermCfg(func=narrow.width_cost,weight=-3.),
        'task_failure':RewardTermCfg(func=task_failure,weight=-100.),
    })
    cfg.terminations={k:v for k,v in cfg.terminations.items() if not k.startswith('bridge_')}
    cfg.terminations['narrow_width']=TerminationTermCfg(func=narrow.width_failure)
    cfg.terminations['map_boundary']=TerminationTermCfg(func=narrow.map_boundary,time_out=True)
    cfg.metrics={k:v for k,v in cfg.metrics.items() if not k.startswith('bridge_')}
    cfg.metrics.update({
        'wheel_width_max':MetricsTermCfg(func=narrow.width_value,reduce='max'),
        'wheel_width_substep':MetricsTermCfg(func=shared.monitor_width,per_substep=True,reduce='max'),
        'step_climbed':MetricsTermCfg(func=narrow.climbed_metric,reduce='last'),
        'step_height_m':MetricsTermCfg(func=narrow.step_height,reduce='last'),
        'planar_velocity_mae':MetricsTermCfg(func=narrow.tracking_metrics),
    })
    return cfg


def task_failure(env):
    return env.termination_manager.terminated


def dog27_narrow_velocity_ppo_runner_cfg():
    cfg=dog27_narrow_bridge_ppo_runner_cfg()
    cfg.experiment_name='dog27_narrow_velocity'
    return cfg
