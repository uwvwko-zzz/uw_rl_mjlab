"""Dog27 high-platform PPO Teacher."""
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from .gap_env_cfg import dog27_gap_teacher_env_cfg, dog27_gap_teacher_runner_cfg
from .mdp import platform, platform_training


def dog27_platform_teacher_env_cfg(play=False, *, descent=False):
    # Share the command-following and zero-command configuration with Gap Teacher.
    cfg = dog27_gap_teacher_env_cfg(play=play)
    maximum = platform.TEACHER_MAX_HEIGHT
    if play:
        key = 'descent' if descent else 'platform'
        terrains = {key: platform.PlatformTerrainCfg(proportion=1., fixed_height=maximum)}
    else:
        terrains = {
            'platform': platform.PlatformTerrainCfg(proportion=.45, max_height=maximum),
            'descent': platform.PlatformTerrainCfg(proportion=.35, max_height=maximum),
            'flat': platform.PlatformTerrainCfg(proportion=.20, flat=True),
        }
    cfg.commands['twist'] = platform_training.PlatformCommandCfg(
        entity_name='robot', heading_command=False, rel_standing_envs=1. if play else .25,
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
    cfg.events['reset_base'].func = platform_training.reset
    cfg.observations['critic'].terms.pop('gap_edges')
    cfg.observations['critic'].terms['platform_edge'] = ObservationTermCfg(func=platform.edge_observation)
    cfg.rewards.pop('gap_crossing')
    cfg.rewards.pop('gap_landing_recovery')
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
