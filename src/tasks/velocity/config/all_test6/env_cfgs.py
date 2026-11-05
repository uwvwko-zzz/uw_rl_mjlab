"""AllTest6 flat walking with the shared humanoid velocity curriculum."""
from src.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from src.assets.robots.all_test6.robot import get_robot_cfg, get_simplified_robot_cfg

def all_test6_flat_env_cfg(play=False, simplified=False):
    cfg = unitree_g1_flat_env_cfg(play=play)
    cfg.scene.entities = {"robot": get_simplified_robot_cfg() if simplified else get_robot_cfg()}
    cfg.actions["joint_pos"].scale = {
        ".*_(hip_.*|knee)_joint": 0.25,
        ".*_ankle_.*_joint": 0.15,
        "(waist|left_shoulder|right_shoulder|left_elbow|right_elbow|left_wrist|right_wrist).*": 0.1,
    }
    for sensor in cfg.scene.sensors:
        if sensor.name == "self_collision":
            sensor.primary.pattern = "base_link"
            sensor.secondary.pattern = "base_link"
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = ("left_ankle_roll_link_collision", "right_ankle_roll_link_collision")
    # Keep G1's forward/lateral/yaw commands and two-stage velocity curriculum.
    # Start with mild domain randomization for this walking demo.
    cfg.events["base_com"].params["ranges"] = {
        0: (-0.01, 0.01),
        1: (-0.01, 0.01),
        2: (-0.01, 0.01),
    }
    # The G1 factory disables pushes in play mode; preserve that behavior.
    if not play:
        cfg.events["push_robot"].interval_range_s = (8.0, 12.0)
        cfg.events["push_robot"].params["velocity_range"] = {
            "x": (-0.2, 0.2),
            "y": (-0.2, 0.2),
        }
    cfg.scene.num_envs = 1 if play else 4096
    return cfg


def all_test6_stand_walk_env_cfg(play=False, simplified=False):
    """V4: learn stationary support and walk/stop transitions from scratch."""
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from src.tasks.velocity.mdp.standing import (
        standing_stability, standing_joint_motion, standing_foot_motion,
    )
    cfg = all_test6_flat_env_cfg(play=play, simplified=simplified)
    # Explicitly retain v3's effective pose: resolve_expr matches the first
    # regex, so v3's leading .* already overrode its later crouch entries.
    cfg.scene.entities['robot'].init_state.joint_pos = {'.*': 0.0}
    cfg.commands['twist'].rel_standing_envs = .25
    # Existing 3-8s command resampling trains braking and resuming walking.
    cfg.rewards['standing_stability'] = RewardTermCfg(
        func=standing_stability, weight=2.0,
        params={'command_name':'twist', 'sensor_name':'feet_ground_contact',
                'linear_std':.05, 'angular_std':.10, 'min_height':.6})
    cfg.rewards['standing_joint_motion'] = RewardTermCfg(
        func=standing_joint_motion, weight=-.1,
        params={'command_name':'twist', 'asset_cfg':SceneEntityCfg('robot', joint_names='.*')})
    cfg.rewards['standing_foot_motion'] = RewardTermCfg(
        func=standing_foot_motion, weight=-2.0,
        params={'command_name':'twist', 'asset_cfg':SceneEntityCfg('robot', site_names=('left_foot','right_foot'))})
    return cfg


def all_test6_precision_env_cfg(play=False, simplified=False):
    """V5: separate drift objectives and allow small balance corrections."""
    from mjlab.managers.reward_manager import RewardTermCfg
    from src.tasks.velocity.mdp.standing import standing_precision, standing_drift_cost
    cfg = all_test6_stand_walk_env_cfg(play=play, simplified=simplified)
    cfg.rewards.pop('standing_stability')
    cfg.rewards['standing_precision'] = RewardTermCfg(
        func=standing_precision, weight=2.,
        params={'command_name':'twist', 'sensor_name':'feet_ground_contact'})
    cfg.rewards['standing_drift'] = RewardTermCfg(
        func=standing_drift_cost, weight=-.25, params={'command_name':'twist'})
    # Do not over-constrain the uncalibrated zero joint pose at the expense
    # of balancing. Keep its action offset identical for existing GUI support.
    cfg.rewards['pose'].params['std_standing'] = {'.*': .15}
    cfg.rewards['stand_still'].weight = -.2
    return cfg


def all_test6_zero_command_env_cfg(play=False, simplified=False):
    """V6: unmodified V3 environment plus one exact-zero-command cost."""
    from mjlab.managers.reward_manager import RewardTermCfg
    from src.tasks.velocity.mdp.standing import zero_command_drift_cost
    cfg = all_test6_flat_env_cfg(play=play, simplified=simplified)
    cfg.rewards['zero_command_drift'] = RewardTermCfg(
        func=zero_command_drift_cost, weight=-.5,
        params={'command_name': 'twist', 'linear_scale': .02, 'yaw_scale': .03})
    return cfg


def all_test6_zero_bounded_env_cfg(play=False, simplified=False):
    """V7 starts from V3; four reward functions change at zero only."""
    from src.tasks.velocity.mdp import zero_command
    cfg = all_test6_flat_env_cfg(play=play, simplified=simplified)
    cfg.rewards['track_linear_velocity'].func = zero_command.track_linear_velocity
    cfg.rewards['track_angular_velocity'].func = zero_command.track_angular_velocity
    cfg.rewards['stand_still'].func = zero_command.stand_still
    cfg.rewards['is_terminated'].func = zero_command.is_terminated
    return cfg


def all_test6_zero_posture_env_cfg(play=False, simplified=False):
    """V8: V7 bounded velocity costs plus V3's non-saturating pose penalty."""
    from src.tasks.velocity.mdp.rewards import stand_still
    from src.tasks.velocity.mdp.zero_posture import WalkingPosture
    cfg = all_test6_zero_bounded_env_cfg(play=play, simplified=simplified)
    cfg.rewards['stand_still'].func = stand_still
    cfg.rewards['pose'].func = WalkingPosture
    return cfg


def all_test6_zero_posture_scaled_env_cfg(play=False, simplified=False):
    """V9 calibrates exact-zero posture and fall costs, keeping V3 walking."""
    from src.tasks.velocity.mdp.zero_posture_scaled import ZeroPostureCost, is_terminated
    cfg = all_test6_zero_posture_env_cfg(play=play, simplified=simplified)
    cfg.rewards['stand_still'].func = ZeroPostureCost
    cfg.rewards['is_terminated'].func = is_terminated
    return cfg
