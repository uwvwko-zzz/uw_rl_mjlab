"""One depth Student for Dog27 trenches and raised platforms."""
from copy import deepcopy

from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from .gap_env_cfg import dog27_gap_teacher_env_cfg
from .platform_env_cfg import dog27_platform_teacher_env_cfg
from ..stones.stones_env_cfg import dog27_rc_stones_student_cfg, dog27_stones_vision_env_cfg
from .mdp import gap, platform
from ..stones.mdp import stones_vision
from src.assets.robots.dog27.gap_platform_vision import CAMERA_POS, CAMERA_PITCH, CAMERA_FOVY, CAMERA_QUAT


def teacher_route(env):
    terrain = env.scene.terrain
    platform_col = list(terrain.cfg.terrain_generator.sub_terrains).index('platform')
    return (terrain.terrain_types == platform_col).float()[:, None]


def reset_student(env, env_ids, **kwargs):
    gap.reset(env, env_ids, **kwargs)
    platform.clear_state(env, env_ids)
    if hasattr(env, '_stones_depth_valid'):
        env._stones_depth_valid[env_ids] = False


def dog27_obstacle_student_env_cfg(play=False):
    cfg = dog27_gap_teacher_env_cfg(play=play)
    platform_cfg = dog27_platform_teacher_env_cfg(play=play)
    vision = dog27_stones_vision_env_cfg(play=play)
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8., 8.), num_rows=1 if play else platform.TEACHER_LEVELS, num_cols=3,
        curriculum=True, color_scheme='none', sub_terrains={
            'gap': gap.GapTerrainCfg(proportion=.4, fixed_width=gap.TEACHER_MAX_WIDTH),
            'platform': platform.PlatformTerrainCfg(
                proportion=.4, max_height=platform.TEACHER_MAX_HEIGHT,
                fixed_height=platform.TEACHER_MAX_HEIGHT if play else None),
            'flat': gap.GapTerrainCfg(proportion=.2, flat=True),
        })
    # Sample the full platform height range from the start; neither Teacher controls difficulty.
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.curriculum = {}
    raised_scan = deepcopy(next(s for s in platform_cfg.scene.sensors if s.name == 'terrain_scan'))
    raised_scan.name = 'platform_scan'
    camera = next(s for s in vision.scene.sensors if s.name == 'front_depth')
    camera.pos = CAMERA_POS
    camera.quat = CAMERA_QUAT
    camera.fovy = CAMERA_FOVY
    cfg.scene.sensors = (*cfg.scene.sensors, raised_scan, camera)
    cfg.observations['gap_teacher'] = cfg.observations.pop('critic')
    cfg.observations['platform_teacher'] = platform_cfg.observations['critic']
    cfg.observations['platform_teacher'].terms['height_scan'].params['sensor_name'] = 'platform_scan'
    cfg.observations['route'] = ObservationGroupCfg(
        terms={'terrain': ObservationTermCfg(func=teacher_route)}, concatenate_terms=True)
    cfg.observations['depth'] = vision.observations['depth']
    cfg.observations['depth'].terms['image'].func = stones_vision.depth_history_observation
    cfg.events['reset_base'].func = reset_student
    # Metrics are available for evaluation; the Student update only uses imitation loss.
    cfg.metrics['platform_climbed'] = MetricsTermCfg(func=platform.completed, reduce='last')
    cfg.scene.num_envs = 128
    return cfg


def dog27_obstacle_student_runner_cfg():
    cfg = dog27_rc_stones_student_cfg()
    cfg.experiment_name = 'dog27_gap_platform_student'
    return cfg
