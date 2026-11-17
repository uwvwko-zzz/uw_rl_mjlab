"""Independent narrow-stance bridge task; existing Dog27 tasks are unchanged."""
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommandCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg
from src.assets.robots.dog27.dog27_constants import DOG27_LEG_JOINT_NAMES, DOG27_WHEEL_JOINT_NAMES
from .env_cfgs import dog27_flat_blind_env_cfg
from .mdp import narrow_bridge as bridge
from .mdp.observations import finite_height_scan
from .rl_cfg import dog27_blind_ppo_runner_cfg


def dog27_narrow_bridge_env_cfg(play=False):
    cfg = dog27_flat_blind_env_cfg(play=play)
    for group in ('actor', 'critic'):
        cfg.observations[group].terms.pop('phase', None)
    # Privileged terrain scan: ground/bridge group only, excluding robot geometry.
    scan = RayCastSensorCfg(
        name='terrain_scan', frame=ObjRef(type='body', name='base_link', entity='robot'),
        ray_alignment='yaw', pattern=GridPatternCfg(size=(1.6, 1.0), resolution=.1),
        max_distance=5., include_geom_groups=(0,), exclude_parent_body=True,
        debug_vis=False)
    cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (scan,)
    cfg.observations['critic'].terms['height_scan'] = ObservationTermCfg(
        func=finite_height_scan, params={'sensor_name': scan.name}, scale=1./scan.max_distance)
    cfg.episode_length_s = 25.
    cfg.curriculum = {} if play else {
        'bridge_height': CurriculumTermCfg(func=bridge.bridge_curriculum)}
    terrain = cfg.scene.terrain
    terrain.terrain_type = 'generator'
    terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8., 8.), num_rows=1 if play else 5, num_cols=1 if play else 2,
        curriculum=not play, color_scheme='none',
        sub_terrains={'narrow_bridge': bridge.NarrowBridgeTerrainCfg(
            proportion=1. if play else .7, fixed_height=.1 if play else None),
            **({} if play else {'flat_maneuver': bridge.FlatManeuverTerrainCfg(proportion=.3)})})
    terrain.max_init_terrain_level = 0
    cfg.events.pop('push_robot', None)
    cfg.events['reset_base'].func = bridge.reset_bridge
    cfg.events['reset_base'].params['pose_range'] = {
        'x': (-.05, .05), 'y': (-.003, .003), 'yaw': (-.01, .01)}
    cfg.events['reset_base'].params['velocity_range'] = {}
    cfg.events['reset_robot_joints'].params['position_range'] = (0., 0.)
    robot = cfg.scene.entities['robot']
    inward = (-.12, .12, .12, -.12)
    for i, angle in enumerate(inward):
        robot.init_state.joint_pos[DOG27_LEG_JOINT_NAMES[i*3]] = angle
    # Smaller abduction excursions; leave motor gains and physical limits intact.
    cfg.actions['joint_pos'].scale = {'.*_hip_joint': .08,
                                     '.*_(thigh|calf)_joint': .35}
    cfg.commands['twist'] = bridge.BridgeManeuverCommandCfg(
        entity_name='robot', resampling_time_range=(4., 8.),
        rel_standing_envs=.1, heading_command=False,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-.3, .4), lin_vel_y=(0., 0.), ang_vel_z=(-.8, .8)))
    # Privileged bridge geometry belongs only to the asymmetric critic.
    cfg.observations['critic'].terms['bridge_relative'] = ObservationTermCfg(
        func=bridge.bridge_observation)
    # The default fixed-track wheel reference is incorrect for a variable stance.
    cfg.rewards.pop('wheel_roll_tracking', None)
    cfg.rewards.pop('is_terminated', None)
    cfg.rewards['leg_motion_penalty'].weight = -.02
    cfg.rewards['track_angular_velocity'].params['std'] = .5
    cfg.rewards.update({
        'bridge_width': RewardTermCfg(func=bridge.width_cost, weight=-3.),
        'bridge_alignment': RewardTermCfg(func=bridge.alignment_cost, weight=-.5),
        'bridge_progress': RewardTermCfg(func=bridge.progress, weight=3.),
        'bridge_completion': RewardTermCfg(func=bridge.bridge_complete, weight=100.),
        'bridge_front_climb': RewardTermCfg(func=bridge.front_climb_reward, weight=50.),
        'bridge_all_climb': RewardTermCfg(func=bridge.all_climb_reward, weight=100.),
        'bridge_stall': RewardTermCfg(func=bridge.stall_cost, weight=-2.5),
        'bridge_failure': RewardTermCfg(func=bridge.failure_penalty, weight=-100.),
        'zero_command_leg_velocity': RewardTermCfg(func=bridge.zero_command_joint_velocity,
            weight=-.02, params={'asset_cfg': SceneEntityCfg('robot', joint_names=DOG27_LEG_JOINT_NAMES)}),
        'zero_command_wheel_velocity': RewardTermCfg(func=bridge.zero_command_joint_velocity,
            weight=-.04, params={'asset_cfg': SceneEntityCfg('robot', joint_names=DOG27_WHEEL_JOINT_NAMES)}),
        'zero_command_drift': RewardTermCfg(func=bridge.zero_command_drift, weight=-1.),
    })
    cfg.terminations['bridge_width_or_edge'] = TerminationTermCfg(func=bridge.bridge_failure)
    cfg.terminations['bridge_complete'] = TerminationTermCfg(func=bridge.bridge_complete)
    cfg.metrics['bridge_width'] = MetricsTermCfg(func=bridge.width_metric, reduce='max')
    cfg.metrics['bridge_width_substep'] = MetricsTermCfg(
        func=bridge.monitor_width, per_substep=True, reduce='max')
    cfg.metrics['bridge_success'] = MetricsTermCfg(func=bridge.bridge_complete, reduce='last')
    cfg.metrics['bridge_front_climbed'] = MetricsTermCfg(func=bridge.front_climbed_metric, reduce='last')
    cfg.metrics['bridge_all_climbed'] = MetricsTermCfg(func=bridge.all_climbed_metric, reduce='last')
    cfg.metrics['bridge_height_m'] = MetricsTermCfg(func=bridge.bridge_height, reduce='last')
    return cfg


def dog27_narrow_bridge_ppo_runner_cfg():
    cfg = dog27_blind_ppo_runner_cfg()
    cfg.experiment_name = 'dog27_narrow_bridge'
    cfg.actor.distribution_cfg['init_std'] = .25
    cfg.max_iterations = 20000
    return cfg
