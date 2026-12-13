"""Independent flat-ground standing / folded low rolling task for Dog27."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from src.assets.robots.dog27.dog27_constants import (
    DOG27_LEG_JOINT_NAMES,
    DOG27_WHEEL_JOINT_NAMES,
)

from ..locomotion.env_cfgs import dog27_flat_blind_env_cfg
from .mdp.posture import (
    PostureCommandCfg,
    PostureJointPositionActionCfg,
    PostureVelocityCommandCfg,
    clearance_penalty,
    posture_height_tracking,
    posture_tracking,
    settled_leg_motion,
    zero_command_drift,
    zero_command_joint_motion,
    zero_command_pose,
)


def dog27_flat_posture_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dog27_flat_blind_env_cfg(play=play)
    cfg.episode_length_s = 30.0 if not play else int(1e9)
    cfg.curriculum = {}
    # The low reference knee is 2.45 rad, inside the unchanged hard 2.5 rad
    # limit. The original 0.9 soft factor would incorrectly penalize that pose.
    cfg.scene.entities["robot"].articulation.soft_joint_pos_limit_factor = 0.98
    cfg.commands = {
        "posture": PostureCommandCfg(resampling_time_range=(5.0, 9.0)),
        "twist": PostureVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(3.0, 6.0),
            rel_standing_envs=0.35,
            heading_command=False,
            debug_vis=True,
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.5, 0.7),
                lin_vel_y=(-0.3, 0.3),
                ang_vel_z=(-0.8, 0.8),
            ),
        ),
    }
    cfg.actions["joint_pos"] = PostureJointPositionActionCfg(
        entity_name="robot",
        actuator_names=DOG27_LEG_JOINT_NAMES,
        preserve_order=True,
        scale=0.35,
        clip={".*": (-0.6, 0.6)},
    )
    # Keep default-relative proprioception, and append the same explicit mode
    # and transition blend to actor and critic. Actor: 57 x 5 = 285 inputs.
    for group in ("actor", "critic"):
        cfg.observations[group].terms["posture"] = ObservationTermCfg(
            func=envs_mdp.generated_commands,
            params={"command_name": "posture"},
        )
    legs = SceneEntityCfg(
        "robot", joint_names=DOG27_LEG_JOINT_NAMES, preserve_order=True
    )
    for name in ("pose", "stand_still", "leg_motion_penalty"):
        cfg.rewards.pop(name, None)
    cfg.rewards["posture"] = RewardTermCfg(
        func=posture_tracking,
        weight=2.0,
        params={"asset_cfg": legs},
    )
    cfg.rewards["posture_height"] = RewardTermCfg(
        func=posture_height_tracking, weight=1.0
    )
    cfg.rewards["low_clearance"] = RewardTermCfg(func=clearance_penalty, weight=-5.0)
    cfg.rewards["low_leg_motion"] = RewardTermCfg(
        func=settled_leg_motion,
        weight=-0.005,
        params={"asset_cfg": legs},
    )
    wheels = SceneEntityCfg(
        "robot", joint_names=DOG27_WHEEL_JOINT_NAMES, preserve_order=True
    )
    cfg.rewards["zero_command_pose"] = RewardTermCfg(
        func=zero_command_pose,
        weight=-1.0,
        params={"asset_cfg": legs},
    )
    cfg.rewards["zero_command_drift"] = RewardTermCfg(
        func=zero_command_drift, weight=-1.0
    )
    cfg.rewards["zero_command_leg_motion"] = RewardTermCfg(
        func=zero_command_joint_motion,
        weight=-0.02,
        params={"asset_cfg": legs},
    )
    cfg.rewards["zero_command_wheel_motion"] = RewardTermCfg(
        func=zero_command_joint_motion,
        weight=-0.04,
        params={"asset_cfg": wheels},
    )
    cfg.rewards["wheel_roll_tracking"].params["wheel_track"] = 0.488
    # Start with basic motion and deliberate mode transitions, without the rough
    # task's stair reset logic or interval pushes fighting the low stance.
    cfg.events["reset_base"].func = envs_mdp.reset_root_state_uniform
    cfg.events.pop("push_robot", None)
    cfg.events["base_com"].params["ranges"] = {
        0: (-0.015, 0.015),
        1: (-0.015, 0.015),
        2: (-0.01, 0.01),
    }
    return cfg
