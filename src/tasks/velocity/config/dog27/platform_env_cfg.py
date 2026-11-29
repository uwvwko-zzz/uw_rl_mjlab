"""Dog27 high-platform PPO Teacher."""
import os

from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from .gap_env_cfg import dog27_gap_teacher_env_cfg, dog27_gap_teacher_runner_cfg
from .mdp import platform, platform_training
from .rl_cfg import dog27_blind_ppo_runner_cfg


def dog27_platform_teacher_env_cfg(play=False, *, descent=False):
    # Start from the Dog27 velocity baseline via the gap task preset.
    cfg = dog27_gap_teacher_env_cfg(play=play)
    maximum = platform.TEACHER_MAX_HEIGHT
    if play:
        key = 'descent' if descent else 'platform'
        terrains = {key: platform.PlatformTerrainCfg(proportion=1., fixed_height=maximum)}
    else:
        terrains = {
            'platform': platform.PlatformTerrainCfg(proportion=.60, max_height=maximum),
            'descent': platform.PlatformTerrainCfg(proportion=.25, max_height=maximum),
            'flat': platform.PlatformTerrainCfg(proportion=.15, flat=True),
        }
    cfg.commands['twist'] = platform_training.PlatformCommandCfg(
        entity_name='robot', heading_command=False, course_fraction=0. if play else .85, rel_standing_envs=1. if play else .25,
        rel_forward_envs=0. if play else .65, resampling_time_range=(3., 6.),
        ranges=platform_training.PlatformCommandCfg.Ranges(
            lin_vel_x=(-.45, .75), lin_vel_y=(-.30, .30), ang_vel_z=(-.8, .8)))
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8., 8.), num_rows=1 if play else platform.TEACHER_LEVELS,
        num_cols=len(terrains), curriculum=True, color_scheme='none',
        sub_terrains=terrains)
    scan = next(sensor for sensor in cfg.scene.sensors if sensor.name == 'terrain_scan')
    grid = scan.pattern
    scan.pattern = platform.RaisedPlatformScan(
        size=grid.size, resolution=grid.resolution, direction=grid.direction)
    scan.include_geom_groups = (0,)
    cfg.events.pop('gap_resume_levels', None)
    if not play and os.getenv('DOG27_PLATFORM_WARM_CURRICULUM') == '1':
        cfg.events['platform_warm_levels'] = EventTermCfg(
            func=platform_training.seed_ascent_curriculum, mode='startup',
            params={'descent_level': int(os.getenv('DOG27_PLATFORM_DESCENT_START_LEVEL', '0')),
                    'ascent_top_fraction': float(os.getenv('DOG27_PLATFORM_ASCENT_TOP_FRACTION', '0'))})
    cfg.events['reset_base'].func = platform_training.reset
    cfg.observations['critic'].terms.pop('gap_edges')
    cfg.observations['critic'].terms['platform_edge'] = ObservationTermCfg(func=platform.edge_observation)
    for name in (
        'gap_crossing', 'gap_landing_recovery',
        'zero_command_leg_velocity', 'zero_command_wheel_velocity', 'zero_command_drift',
    ):
        cfg.rewards.pop(name)
    cfg.rewards['body_orientation_l2'].func = platform_training.ascent_orientation_cost
    cfg.rewards['body_ang_vel'].func = platform_training.ascent_angular_velocity_cost
    cfg.rewards['platform_rear_ascent'] = RewardTermCfg(func=platform.rear_ascent_reward, weight=1.)
    cfg.rewards['platform_descent'] = RewardTermCfg(func=platform_training.descent_reward, weight=1.)
    cfg.rewards['platform_pure_maneuver'] = RewardTermCfg(func=platform_training.maneuver_cost, weight=-.75)
    cfg.rewards['platform_ascent'] = RewardTermCfg(func=platform.ascent_reward, weight=1.)
    cfg.terminations.pop('gap_fall')
    cfg.terminations.pop('gap_tile_boundary')
    cfg.terminations['platform_boundary'] = TerminationTermCfg(func=platform.boundary, time_out=True)
    cfg.metrics.pop('gap_crossed')
    cfg.metrics['platform_front_supported'] = MetricsTermCfg(func=platform.front_supported, reduce='last')
    cfg.metrics['platform_rear_supported'] = MetricsTermCfg(func=platform.rear_supported, reduce='last')
    cfg.metrics['platform_all_supported'] = MetricsTermCfg(func=platform.all_supported, reduce='last')
    cfg.metrics['platform_stable_duration_s'] = MetricsTermCfg(func=platform.stable_duration, reduce='last')
    cfg.metrics['platform_climbed'] = MetricsTermCfg(func=platform.completed, reduce='last')
    cfg.metrics['platform_descended'] = MetricsTermCfg(func=platform_training.descended, reduce='last')
    cfg.curriculum = {} if play else {'platform_height': CurriculumTermCfg(func=platform_training.curriculum)}
    return cfg


def dog27_platform_teacher_runner_cfg():
    cfg = dog27_gap_teacher_runner_cfg()
    cfg.experiment_name = 'dog27_platform_teacher'
    return cfg


def dog27_platform_blind_env_cfg(play=False):
    cfg = dog27_platform_teacher_env_cfg(play=play)
    # CG was more stable than Newton in the blind platform contact replay.
    cfg.sim.mujoco.solver = 'cg'
    generator = cfg.scene.terrain.terrain_generator
    generator.sub_terrains = {'platform': generator.sub_terrains['platform']}
    generator.sub_terrains['platform'].proportion = 1.
    generator.num_cols = 1
    twist = cfg.commands['twist']
    if not play:
        twist.course_fraction = .65
        twist.rel_standing_envs = .35
        twist.rel_forward_envs = 0.
        twist.single_axis_movement = True
    cfg.events.pop('platform_warm_levels', None)
    cfg.events['reset_base'].func = platform.reset
    cfg.rewards.pop('platform_descent')
    cfg.rewards['platform_straight_ascent'] = RewardTermCfg(
        func=platform_training.straight_ascent_cost, weight=-2.,
    )
    cfg.metrics.pop('platform_descended')
    return cfg


def dog27_platform_blind_runner_cfg():
    cfg = dog27_blind_ppo_runner_cfg()
    cfg.experiment_name = 'dog27_platform_blind'
    return cfg
