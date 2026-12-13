"""Dedicated blind Dog27 wall task: 80% walls, 20% flat command rehearsal."""
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from ..locomotion.env_cfgs import dog27_rough_blind_env_cfg
from ..locomotion.rl_cfg import dog27_blind_ppo_runner_cfg
from .mdp import high_wall as wall
from ..locomotion.mdp.stair_lane import HighWallCfg,LaneCommandCfg


def dog27_high_wall_env_cfg(play=False):
    cfg=dog27_rough_blind_env_cfg(play=play)
    cfg.episode_length_s=20.
    cfg.scene.terrain.terrain_generator=TerrainGeneratorCfg(
        size=(8.,8.),num_rows=1 if play else 10,num_cols=2,curriculum=True,
        difficulty_range=(0.,.65),color_scheme='none',sub_terrains={
            'flat':wall.WallFlatCfg(proportion=.2),
            'high_wall':HighWallCfg(proportion=.8,fixed_height=.3 if play else None)})
    cfg.scene.terrain.max_init_terrain_level=0
    cfg.commands['twist']=LaneCommandCfg(
        entity_name='robot',resampling_time_range=(3.,6.),heading_command=False,
        rel_standing_envs=.3,ranges=LaneCommandCfg.Ranges(
            lin_vel_x=(-.5,.8),lin_vel_y=(-.2,.2),ang_vel_z=(-.8,.8)))
    cfg.events['reset_base'].func=wall.reset
    cfg.events['reset_base'].params['pose_range']={'x':(-.1,.1),'y':(-.06,.06),'yaw':(-.05,.05)}
    cfg.rewards.pop('commanded_uphill_progress',None)
    cfg.metrics.pop('course_performance',None)
    cfg.metrics['walls_completed']=MetricsTermCfg(func=wall.collect,reduce='last')
    cfg.curriculum={} if play else {'wall_height':CurriculumTermCfg(func=wall.curriculum)}
    cfg.terminations['map_boundary']=TerminationTermCfg(func=wall.boundary,time_out=True)
    if play:
        cfg.events={k:v for k,v in cfg.events.items() if v.mode=='reset'}
    return cfg


def dog27_high_wall_ppo_runner_cfg():
    cfg=dog27_blind_ppo_runner_cfg()
    cfg.experiment_name='dog27_high_wall'
    return cfg
