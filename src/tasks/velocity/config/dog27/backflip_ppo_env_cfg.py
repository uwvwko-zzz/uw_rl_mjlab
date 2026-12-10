"""Dog27 standing nose-up backflip with native contact and flight rewards."""

from copy import deepcopy

from mjlab.managers import MetricsTermCfg

from .side_flip_env_cfg import dog27_side_flip_env_cfg, dog27_side_flip_runner_cfg, flip_term


def dog27_backflip_ppo_env_cfg(play=False):
    cfg = dog27_side_flip_env_cfg(play=play)
    # The shared one-shot command carries phase and unwrapped flip progress.
    command = cfg.commands['side_roll']
    command.rotation_axis = 1
    command.rotation_direction = -1
    command.assisted_floor_fraction = 0.

    # The side-flip tuck reward uses absolute roll inertia thresholds.
    cfg.rewards.pop('midair_compact_roll')
    cfg.rewards['landing_preparation'].weight = 10.
    cfg.rewards['touchdown_quality'].weight = 4.
    cfg.rewards['success'].weight = 12.

    cfg.metrics['launch_pitch_rate_rad_s'] = cfg.metrics.pop('launch_roll_rate_rad_s')
    wheel_first = cfg.metrics['standing_wheel_first']
    cfg.metrics['standing_body_contact_at_touchdown'] = MetricsTermCfg(
        func=flip_term,
        params={**deepcopy(wheel_first.params), 'name': 'standing_body_contact_at_touchdown'},
        reduce='max',
    )
    return cfg


def dog27_backflip_ppo_runner_cfg():
    cfg = dog27_side_flip_runner_cfg()
    cfg.experiment_name = 'dog27_backflip_ppo'
    return cfg
