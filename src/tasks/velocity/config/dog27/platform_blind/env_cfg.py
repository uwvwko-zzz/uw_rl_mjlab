"""Dog27 blind platform ascent with proprioceptive policy observations."""

from mjlab.managers.reward_manager import RewardTermCfg

from ..gap_platform.mdp import platform
from ..gap_platform.platform_env_cfg import dog27_platform_teacher_env_cfg
from .mdp.rewards import straight_ascent_cost


def dog27_platform_blind_env_cfg(play=False):
    cfg = dog27_platform_teacher_env_cfg(play=play)
    # CG was more stable than Newton in the blind platform contact replay.
    cfg.sim.mujoco.solver = "cg"
    generator = cfg.scene.terrain.terrain_generator
    generator.sub_terrains = {"platform": generator.sub_terrains["platform"]}
    generator.sub_terrains["platform"].proportion = 1.0
    generator.num_cols = 1
    twist = cfg.commands["twist"]
    if not play:
        twist.course_fraction = 0.65
        twist.rel_standing_envs = 0.35
        twist.rel_forward_envs = 0.0
        twist.single_axis_movement = True
    cfg.events.pop("platform_warm_levels", None)
    cfg.events["reset_base"].func = platform.reset
    cfg.rewards.pop("platform_descent")
    cfg.rewards["platform_straight_ascent"] = RewardTermCfg(
        func=straight_ascent_cost,
        weight=-2.0,
    )
    cfg.metrics.pop("platform_descended")
    return cfg
