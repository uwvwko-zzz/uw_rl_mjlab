"""Blind narrow stance: commanded velocity and wide steps, no bridge route."""

from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from src.assets.robots.dog27.dog27_constants import (
    DOG27_LEG_JOINT_NAMES,
    DOG27_WHEEL_JOINT_NAMES,
)

from ..locomotion.env_cfgs import dog27_flat_blind_env_cfg
from ..locomotion.mdp import zero_command
from ..locomotion.mdp.observations import finite_height_scan
from ..locomotion.rl_cfg import dog27_blind_ppo_runner_cfg
from .mdp import narrow_velocity as narrow


def dog27_narrow_velocity_env_cfg(play=False):
    cfg = dog27_flat_blind_env_cfg(play=play)
    for group in ("actor", "critic"):
        cfg.observations[group].terms.pop("phase", None)
    # Privileged terrain scan: terrain group only, excluding robot geometry.
    scan = RayCastSensorCfg(
        name="terrain_scan",
        frame=ObjRef(type="body", name="base_link", entity="robot"),
        ray_alignment="yaw",
        pattern=GridPatternCfg(size=(1.6, 1.0), resolution=0.1),
        max_distance=5.0,
        include_geom_groups=(0,),
        exclude_parent_body=True,
        debug_vis=False,
    )
    cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (scan,)
    cfg.observations["critic"].terms["height_scan"] = ObservationTermCfg(
        func=finite_height_scan,
        params={"sensor_name": scan.name},
        scale=1.0 / scan.max_distance,
    )
    terrain = cfg.scene.terrain
    terrain.terrain_type = "generator"
    cfg.events.pop("push_robot", None)
    cfg.events["reset_base"].params["velocity_range"] = {}
    cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
    robot = cfg.scene.entities["robot"]
    inward = (-0.12, 0.12, 0.12, -0.12)
    for i, angle in enumerate(inward):
        robot.init_state.joint_pos[DOG27_LEG_JOINT_NAMES[i * 3]] = angle
    # Smaller abduction excursions; leave motor gains and physical limits intact.
    cfg.actions["joint_pos"].scale = {
        ".*_hip_joint": 0.08,
        ".*_(thigh|calf)_joint": 0.35,
    }
    # The default fixed-track wheel reference is incorrect for a variable stance.
    cfg.rewards.pop("wheel_roll_tracking", None)
    cfg.rewards.pop("is_terminated", None)
    cfg.rewards["leg_motion_penalty"].weight = -0.02
    cfg.rewards.update(
        {
            "zero_command_leg_velocity": RewardTermCfg(
                func=zero_command.zero_command_joint_velocity,
                weight=-0.02,
                params={
                    "asset_cfg": SceneEntityCfg(
                        "robot", joint_names=DOG27_LEG_JOINT_NAMES
                    )
                },
            ),
            "zero_command_wheel_velocity": RewardTermCfg(
                func=zero_command.zero_command_joint_velocity,
                weight=-0.04,
                params={
                    "asset_cfg": SceneEntityCfg(
                        "robot", joint_names=DOG27_WHEEL_JOINT_NAMES
                    )
                },
            ),
            "zero_command_drift": RewardTermCfg(
                func=zero_command.zero_command_drift, weight=-1.0
            ),
        }
    )
    cfg.episode_length_s = 20.0
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(12.0, 12.0),
        num_rows=1 if play else 5,
        num_cols=2,
        curriculum=not play,
        color_scheme="none",
        sub_terrains={
            "flat": narrow.WideStepTerrainCfg(step=False, proportion=0.5),
            "wide_step": narrow.WideStepTerrainCfg(
                proportion=0.5, fixed_height=0.1 if play else None
            ),
        },
    )
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.curriculum = (
        {}
        if play
        else {"step_height": CurriculumTermCfg(func=narrow.height_curriculum)}
    )
    cfg.events["reset_base"].func = narrow.reset_narrow
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (-0.5, 0.5),
        "y": (-1.5, 1.5),
        "yaw": (-0.15, 0.15),
    }
    cfg.commands["twist"] = narrow.NarrowVelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=(3.0, 6.0),
        heading_command=False,
        ranges=narrow.NarrowVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.8, 0.8), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0)
        ),
    )
    cfg.observations["critic"].terms["wheel_width"] = ObservationTermCfg(
        func=narrow.width_observation
    )
    cfg.rewards["track_linear_velocity"].weight = 2.0
    cfg.rewards["track_linear_velocity"].params["std"] = 0.25
    cfg.rewards["track_angular_velocity"].params["std"] = 0.35
    cfg.rewards.update(
        {
            "velocity_error": RewardTermCfg(func=narrow.velocity_error, weight=-0.5),
            "yaw_error": RewardTermCfg(func=narrow.yaw_error, weight=-0.25),
            "narrow_width": RewardTermCfg(func=narrow.width_cost, weight=-3.0),
            "task_failure": RewardTermCfg(func=task_failure, weight=-100.0),
        }
    )
    cfg.terminations["narrow_width"] = TerminationTermCfg(func=narrow.width_failure)
    cfg.terminations["map_boundary"] = TerminationTermCfg(
        func=narrow.map_boundary, time_out=True
    )
    cfg.metrics.update(
        {
            "wheel_width_max": MetricsTermCfg(func=narrow.width_value, reduce="max"),
            "wheel_width_substep": MetricsTermCfg(
                func=narrow.monitor_width, per_substep=True, reduce="max"
            ),
            "step_climbed": MetricsTermCfg(func=narrow.climbed_metric, reduce="last"),
            "step_height_m": MetricsTermCfg(func=narrow.step_height, reduce="last"),
            "planar_velocity_mae": MetricsTermCfg(func=narrow.tracking_metrics),
        }
    )
    return cfg


def task_failure(env):
    return env.termination_manager.terminated


def dog27_narrow_velocity_ppo_runner_cfg():
    cfg = dog27_blind_ppo_runner_cfg()
    cfg.actor.distribution_cfg["init_std"] = 0.25
    cfg.max_iterations = 20000
    cfg.experiment_name = "dog27_narrow_velocity"
    return cfg
