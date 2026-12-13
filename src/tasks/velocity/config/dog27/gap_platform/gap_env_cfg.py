"""Command-following Dog27 gap Teacher; no camera or student required."""
import os

from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from src.assets.robots.dog27.dog27_constants import DOG27_LEG_JOINT_NAMES, DOG27_WHEEL_JOINT_NAMES
from ..locomotion.env_cfgs import dog27_rough_blind_env_cfg
from .mdp import gap
from ..locomotion.mdp import zero_command
from ..locomotion.rl_cfg import dog27_blind_ppo_runner_cfg


def dog27_gap_teacher_env_cfg(play=False):
    cfg = dog27_rough_blind_env_cfg(play=play)
    cfg.episode_length_s = 20.
    terrains = {'gap': gap.GapTerrainCfg(proportion=.8, max_width=gap.TEACHER_MAX_WIDTH,
                                      fixed_width=gap.TEACHER_MAX_WIDTH if play else None)}
    if not play:
        terrains['flat'] = gap.GapTerrainCfg(proportion=.2, flat=True)
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8., 8.), num_rows=1 if play else gap.TEACHER_LEVELS, num_cols=len(terrains),
        curriculum=True, color_scheme='none', sub_terrains=terrains,
    )
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.commands['twist'] = gap.GapCommandCfg(
        entity_name='robot', heading_command=False, rel_standing_envs=1. if play else .25,
        rel_forward_envs=0. if play else .5, resampling_time_range=(3., 6.),
        ranges=gap.GapCommandCfg.Ranges(lin_vel_x=(-.45, .75), lin_vel_y=(-.30, .30),
                                        ang_vel_z=(-.8, .8)),
    )
    cfg.events['reset_base'].func = gap.reset
    cfg.events['reset_base'].params['pose_range'] = (
        {} if play else {'x': (-.15, .15), 'y': (-.15, .15), 'yaw': (-.12, .12)})
    cfg.events['reset_base'].params['velocity_range'] = {}
    cfg.observations['critic'].terms['gap_edges'] = ObservationTermCfg(func=gap.edge_observation)

    for name in ('wall_completion', 'commanded_uphill_progress'):
        cfg.rewards.pop(name, None)
    cfg.rewards.update(
        gap_landing_recovery=RewardTermCfg(func=gap.recovery_cost, weight=-1.),
        gap_crossing=RewardTermCfg(func=gap.crossing_reward, weight=2.),
        zero_command_leg_velocity=RewardTermCfg(
            func=zero_command.zero_command_joint_velocity, weight=-.02,
            params={'threshold': .02, 'asset_cfg': SceneEntityCfg('robot', joint_names=DOG27_LEG_JOINT_NAMES)}),
        zero_command_wheel_velocity=RewardTermCfg(
            func=zero_command.zero_command_joint_velocity, weight=-.04,
            params={'threshold': .02, 'asset_cfg': SceneEntityCfg('robot', joint_names=DOG27_WHEEL_JOINT_NAMES)}),
        zero_command_drift=RewardTermCfg(func=zero_command.zero_command_drift, weight=-1., params={'threshold': .02}),
    )
    cfg.terminations['gap_fall'] = TerminationTermCfg(func=gap.lower_floor)
    cfg.terminations['gap_tile_boundary'] = TerminationTermCfg(func=gap.boundary, time_out=True)
    cfg.metrics.pop('course_performance', None)
    cfg.metrics['gap_crossed'] = MetricsTermCfg(func=gap.completed, reduce='last')
    cfg.curriculum = {} if play else {'gap_width': CurriculumTermCfg(func=gap.curriculum)}
    if not play and os.getenv('DOG27_GAP_RESTORE_CURRICULUM') == '1':
        cfg.events['gap_resume_levels'] = EventTermCfg(func=gap.seed_resume_curriculum, mode='startup')
    if play:
        cfg.events = {k: v for k, v in cfg.events.items() if v.mode == 'reset'}
    return cfg


def dog27_gap_teacher_runner_cfg():
    cfg = dog27_blind_ppo_runner_cfg()
    cfg.experiment_name = 'dog27_gap_teacher'
    cfg.obs_groups = {'actor': ('actor', 'critic'), 'critic': ('critic',)}
    return cfg
