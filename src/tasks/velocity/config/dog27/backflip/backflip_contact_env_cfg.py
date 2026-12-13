"""Standing Dog27 backflip. Only native launches, including during exploration."""

import math

import torch
from mjlab.managers import MetricsTermCfg, RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from .backflip_ppo_env_cfg import (
    backflip_dynamics_term, dog27_backflip_ppo_env_cfg,
    dog27_backflip_ppo_runner_cfg, pitch_dynamics,
)
from ..side_flip.side_flip_env_cfg import FLIGHT, LAND, PUSH, body_mass_fractions


def launch_score(vz, momentum, ramp):
    """Dimensionless shaping scales, not hard feasibility thresholds."""
    lift = (vz / 2.4).clamp(0., 1.)
    spin = (momentum / 10.).clamp(0., 1.)
    balanced = 2. * lift * spin / (lift + spin + 1.e-6)
    # Bootstrap with vertical impulse, retain pitch incentives from step one.
    return (1. - ramp) * (.55 * lift + .15 * spin) + (.30 + .70 * ramp) * balanced


def contact_term(env, name, legs, wheels, *, mature=False):
    cmd = env.command_manager.get_term('side_roll')
    terms = cmd.sample(legs, wheels)
    if name in terms:
        return terms[name]

    robot = env.scene['robot'].data
    dt = env.step_dt
    inertia, momentum = pitch_dynamics(env)
    vz = (body_mass_fractions(robot) * robot.body_com_lin_vel_w[:, :, 2]).sum(1)
    force = env.scene['backflip_self'].data.force_history.norm(dim=-1).flatten(1).amax(1)
    impact = ((force - 5.) / 100.).clamp(0., 1.)
    push = (cmd.phase == PUSH) & ~cmd.failed
    flight = (cmd.phase == FLIGHT) & ~cmd.failed & ~terms['touchdown']
    launch = flight & (cmd.flight_time == 0.)
    ramp = min(env.common_step_counter / 24000., 1.) if cmd.cfg.automatic and not mature else 1.
    quality = launch_score(vz, momentum, ramp)
    upright = (-robot.projected_gravity_b[:, 2]).clamp(0., 1.)
    terms['ground_drive'] = push * upright * quality * (vz > 0.)
    terms['liftoff'] = launch * quality / dt
    terms['pitch_momentum'] = momentum
    terms['launch_momentum_kg_m2_s'] = launch * momentum
    terms['launch_inertia_kg_m2'] = launch * inertia
    terms['push_self_hit'] = (push | launch) * (force > 5.).float()
    terms['flight_self_hit'] = (flight & ~launch) * (force > 5.).float()
    terms['self_impact'] = impact

    # Reward compactness per radian gained, never for waiting in a folded pose.
    # Stop incentivizing smaller inertia below the soft floor. H/I alone
    # cannot predict root rotation while the legs move relative to the body.
    angle = cmd.rotation
    release = ((math.radians(295.) - angle) / math.radians(55.)).clamp(0., 1.)
    compact = ((1.40 - inertia) / .50).clamp(0., 1.)
    terms['clean_tuck'] = (
        flight * (force <= 5.) * release * compact * terms['progress'].clamp_min(0.)
    )
    # Ease the transition from under-rotation to wheels-first landing, without
    # paying for rolling along the floor or completing another revolution.
    gap = (math.tau - angle).abs()
    alignment = (1. - gap / math.radians(120.)).clamp_min(0.)
    rate = cmd.directed_spin(robot.root_link_ang_vel_b)
    braking = torch.exp(-(rate / 6.).square())
    terms['arrival'] = terms['touchdown'] * alignment.square() * (.3 + .7 * upright) / dt
    # Encourage deployment only late in descent. Penalizing rotation early
    # would make it profitable to stop at the apex.
    late = ((angle - math.radians(300.)) / math.radians(50.)).clamp(0., 1.)
    error = robot.joint_pos[:, legs.joint_ids] - robot.default_joint_pos[:, legs.joint_ids]
    pose = torch.exp(-error.square().mean(1) / .45**2)
    terms['deploy'] = flight * (vz < 0.) * late * upright * alignment * (.6 * pose + .4 * braking)
    support = env.scene['wheel_ground_contact'].data.found.reshape(env.num_envs, 4, -1)
    contact_fraction = (support > 0).any(2).float().mean(1)
    terms['recover'] = (cmd.phase == LAND) * ~cmd.failed * contact_fraction * pose * upright * braking
    terms['turn_270'] = (terms['touchdown'] & (angle >= math.radians(270.))).float()
    terms['turn_330'] = (terms['touchdown'] & (angle >= math.radians(330.))).float()
    return terms[name]


def dog27_backflip_contact_env_cfg(play=False):
    cfg = dog27_backflip_ppo_env_cfg(play=play)
    cmd = cfg.commands['side_roll']
    cmd.assisted_fraction = 0.
    cmd.assisted_floor_fraction = 0.
    cmd.full_flip_from_start = True
    cfg.scene.sensors = (*cfg.scene.sensors, ContactSensorCfg(
        name='backflip_self',
        primary=ContactMatch(mode='subtree', pattern='base_link', entity='robot'),
        secondary=ContactMatch(mode='subtree', pattern='base_link', entity='robot'),
        fields=('found', 'force'), reduce='maxforce', num_slots=1,
        history_length=cfg.decimation,
    ))
    # Drop the side-flip launch stack and the pitch-rate/inertia variants.
    for name in ('push', 'preload', 'jump_drive', 'jump_takeoff', 'launch',
                 'coupled_drive', 'launch_quality', 'launch_lift', 'pitch_takeoff',
                 'pitch_tuck', 'useful_airtime'):
        del cfg.rewards[name]
    cfg.metrics = {k: v for k, v in cfg.metrics.items() if v.func is not backflip_dynamics_term}
    for name in ('standing_launch_target', 'assisted_reset', 'assisted_success'):
        del cfg.metrics[name]
    geometry = cfg.rewards['stand'].params
    for name, weight in {
        'ground_drive': 5., 'liftoff': 6., 'clean_tuck': 2.,
        'self_impact': -10., 'arrival': 3., 'deploy': 6., 'recover': 5.,
    }.items():
        cfg.rewards[name] = RewardTermCfg(
            func=contact_term, weight=weight, params={**geometry, 'name': name},
        )
    for name in ('launch_momentum_kg_m2_s', 'launch_inertia_kg_m2',
                 'push_self_hit', 'flight_self_hit', 'turn_270', 'turn_330'):
        cfg.metrics[name] = MetricsTermCfg(
            func=contact_term, params={**geometry, 'name': name}, reduce='max',
        )
    for name, weight in {
        'progress': 12., 'late_progress': 6., 'landing': 6.,
        'touchdown_quality': 5., 'success': 15., 'wheel_leg_proximity': -3.,
    }.items():
        cfg.rewards[name].weight = weight
    return cfg


def dog27_backflip_contact_runner_cfg():
    cfg = dog27_backflip_ppo_runner_cfg()
    cfg.experiment_name = 'dog27_backflip_contact'
    return cfg
