"""AllTest6 flat walking with the shared humanoid velocity curriculum."""
from src.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from src.assets.robots.all_test6.robot import get_robot_cfg

from src.tasks.velocity.mdp import zero_command
from src.tasks.velocity.mdp.zero_posture import WalkingPosture
from src.tasks.velocity.mdp.zero_posture_scaled import ZeroPostureCost, is_terminated


def all_test6_zero_posture_scaled_env_cfg(play=False):
    """V9 keeps the walking curriculum and calibrates costs at exact zero."""
    cfg = unitree_g1_flat_env_cfg(play=play)
    cfg.scene.entities = {"robot": get_robot_cfg()}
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

    cfg.rewards["track_linear_velocity"].func = zero_command.track_linear_velocity
    cfg.rewards["track_angular_velocity"].func = zero_command.track_angular_velocity
    cfg.rewards["pose"].func = WalkingPosture
    cfg.rewards["stand_still"].func = ZeroPostureCost
    cfg.rewards["is_terminated"].func = is_terminated
    return cfg
