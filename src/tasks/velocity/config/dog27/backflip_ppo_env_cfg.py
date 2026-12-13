"""Dog27 standing nose-up backflip with native contact and flight rewards."""

import math
from copy import deepcopy
from dataclasses import replace

import torch
from mjlab.managers import MetricsTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from src.assets.robots.dog27.dog27_constants import DOG27_LEG_JOINT_NAMES

from .side_flip_env_cfg import (
    FLIGHT, PUSH, collision_clearance, dog27_side_flip_env_cfg, dog27_side_flip_runner_cfg, flip_term,
)


def pitch_dynamics(env):
    """Whole-body inertia and angular momentum about the COM along body -Y."""
    robot = env.scene['robot'].data
    ids = robot.indexing.body_ids
    mass = robot.model.body_mass[:, ids, None]
    position = robot.body_com_pos_w
    center = (mass * position).sum(1, keepdim=True) / mass.sum(1, keepdim=True)
    lever = position - center
    axis = torch.zeros_like(center[:, 0])
    axis[:, 1] = -1.
    axis = quat_apply(robot.root_link_quat_w, axis)[:, None, :].expand_as(lever)
    local_axis = quat_apply_inverse(robot.body_com_quat_w, axis)
    local_spin = quat_apply_inverse(robot.body_com_quat_w, robot.body_com_ang_vel_w)
    inertia_axis = robot.model.body_inertia[:, ids] * local_axis
    tangent = torch.cross(axis, lever, dim=-1)
    inertia = (inertia_axis * local_axis + mass * tangent.square()).sum((1, 2))
    momentum = (inertia_axis * local_spin + mass * tangent * robot.body_com_lin_vel_w).sum((1, 2))
    return inertia, momentum


def backflip_dynamics_term(env, name, legs, wheels, *, dense_tuck=False):
    term = env.command_manager.get_term('side_roll')
    # sample() supplies a fresh dictionary each control step, shared by reward and metric managers.
    terms = term.sample(legs, wheels)
    if name in terms:
        return terms[name]
    inertia, momentum = pitch_dynamics(env)
    launch = terms['launch'] > 0.
    lift = (term.launch_speed / 2.6).clamp(0., 1.)
    spin = (momentum / 9.).clamp(0., 1.)
    terms['pitch_takeoff'] = launch * lift * spin / env.step_dt
    terms['launch_momentum_kg_m2_s'] = launch * momentum

    airborne = (term.phase == FLIGHT) & ~term.failed & ~terms['touchdown']
    angle = term.rotation
    release = ((math.radians(300.) - angle) / math.radians(30.)).clamp(0., 1.)
    if dense_tuck:
        rate = term.directed_spin(env.scene['robot'].data.root_link_ang_vel_b)
        launch_rate = (term.launch_spin / 16.).clamp(0., 1.)
        terms['pitch_takeoff'] *= launch_rate
        terms['launch_inertia_kg_m2'] = launch * inertia
        # Smooth feedback even for extended legs. Prioritize the first 120 ms.
        compact = torch.sigmoid((1.05 - inertia) / 0.25)
        early = (1. - term.flight_time / 0.12).clamp(0., 1.)
        terms['pitch_tuck'] = airborne * compact * (1. + early) * release
        terms['pitch_drive'] = airborne * (rate / 16.).clamp(0., 1.).square() * release
    else:
        progress = terms['progress'].clamp_min(0.)
        compact = ((1.65 - inertia) / 0.95).clamp(0., 1.)
        tuck = (angle / math.radians(90.)).clamp(0., 1.)
        terms['pitch_tuck'] = airborne * progress * compact * tuck * release
    middle = (angle >= math.pi) & (angle < math.radians(270.))
    terms['midflip_inertia_kg_m2'] = airborne * middle * inertia
    return terms[name]


def backflip_landing_preparation(env, body_geoms, wheel_geoms):
    term = env.command_manager.get_term('side_roll')
    airborne = (term.phase == FLIGHT) & ~term.failed & ~term._terms['touchdown']
    wheel_height = collision_clearance(env, wheel_geoms)
    body_height = collision_clearance(env, body_geoms)
    lead = ((body_height - wheel_height) / 0.08).clamp(0., 1.)
    near = (1. - wheel_height.clamp_min(0.) / 0.45).clamp(0., 1.)
    ready = ((term.rotation - math.radians(270.)) / math.radians(60.)).clamp(0., 1.)
    upright = (-env.scene['robot'].data.projected_gravity_b[:, 2]).clamp(0., 1.)
    return airborne * ready * upright * lead * near


def wheel_leg_proximity(env, wheels, links):
    """Soft buffer around the opposing leg's rods and knee, before contact."""
    robot = env.scene['robot']
    positions = env.sim.data.geom_xpos
    centers = positions[:, robot.indexing.geom_ids[wheels.geom_ids]]
    obstacles = positions[:, robot.indexing.geom_ids[links.geom_ids]].reshape(env.num_envs, 4, 3, 3)
    # Wheel radius 97 mm, knee radius 38 mm. Rod centers are proxies only.
    distance = (centers[:, :, None] - obstacles).norm(dim=-1).amin(dim=(1, 2))
    return ((0.16 - distance) / 0.06).clamp_min(0.).square()


def mirror_error(env, legs):
    phase = env.command_manager.get_term('side_roll').phase
    angles = env.scene['robot'].data.joint_pos[:, legs.joint_ids].reshape(env.num_envs, 2, 2, 3)
    # Left/right angles have opposite signs for mirrored Dog27 poses.
    error = (angles[:, :, 0] + angles[:, :, 1]).square().mean(dim=(1, 2))
    return ((phase == PUSH) | (phase == FLIGHT)) * error


def dog27_backflip_ppo_env_cfg(play=False):
    cfg = dog27_side_flip_env_cfg(play=play)
    robot = cfg.scene.entities['robot']
    robot.collisions = tuple(replace(rule, conaffinity=1) for rule in robot.collisions)
    # The shared one-shot command carries phase and unwrapped flip progress.
    command = cfg.commands['side_roll']
    command.rotation_axis = 1
    command.rotation_direction = -1
    command.assisted_floor_fraction = 0.

    # The side-flip tuck reward uses absolute roll inertia thresholds.
    cfg.rewards.pop('midair_compact_roll')
    geometry = cfg.rewards['stand'].params
    for name, weight in (('pitch_takeoff', 6.), ('pitch_tuck', 9.)):
        cfg.rewards[name] = RewardTermCfg(
            func=backflip_dynamics_term, weight=weight, params={**geometry, 'name': name},
        )
    for name in ('launch_momentum_kg_m2_s', 'midflip_inertia_kg_m2'):
        cfg.metrics[name] = MetricsTermCfg(
            func=backflip_dynamics_term, params={**geometry, 'name': name}, reduce='max',
        )
    cfg.rewards['landing_preparation'].func = backflip_landing_preparation
    cfg.rewards['landing_preparation'].weight = 10.
    cfg.rewards['touchdown_quality'].weight = 4.
    cfg.rewards['success'].weight = 12.
    wheels = tuple(f'{leg}_wheel_collision' for leg in ('FR', 'FL', 'RR', 'RL'))
    links = tuple(
        f'{leg}_{part}_collision' for leg in ('RR', 'RL', 'FR', 'FL')
        for part in ('thigh_1', 'thigh_2', 'calf_1')
    )
    proximity = {
        'wheels': SceneEntityCfg('robot', geom_names=wheels, preserve_order=True),
        'links': SceneEntityCfg('robot', geom_names=links, preserve_order=True),
    }
    cfg.rewards['wheel_leg_proximity'] = RewardTermCfg(func=wheel_leg_proximity, weight=-6., params=proximity)
    cfg.metrics['peak_wheel_leg_cost'] = MetricsTermCfg(
        func=wheel_leg_proximity, params=deepcopy(proximity), reduce='max',
    )
    cfg.rewards['mirror_error'] = RewardTermCfg(
        func=mirror_error, weight=-1.5,
        params={'legs': SceneEntityCfg('robot', joint_names=DOG27_LEG_JOINT_NAMES, preserve_order=True)},
    )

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


def dog27_backflip_tuck_env_cfg(play=False):
    cfg = dog27_backflip_ppo_env_cfg(play=play)
    cfg.rewards['launch_lift'].weight = 5.
    cfg.rewards['pitch_takeoff'].weight = 2.
    cfg.rewards['pitch_tuck'].weight = 6.
    geometry = cfg.rewards['stand'].params
    cfg.rewards['pitch_drive'] = RewardTermCfg(
        func=backflip_dynamics_term, weight=8., params={**geometry, 'name': 'pitch_drive'},
    )
    cfg.metrics['launch_inertia_kg_m2'] = MetricsTermCfg(
        func=backflip_dynamics_term, params={**geometry, 'name': 'launch_inertia_kg_m2'}, reduce='max',
    )
    # All consumers of the per-step cache must use the same reward variant.
    for item in (*cfg.rewards.values(), *cfg.metrics.values()):
        if item.func is backflip_dynamics_term:
            item.params['dense_tuck'] = True
    return cfg


def dog27_backflip_tuck_runner_cfg():
    cfg = dog27_backflip_ppo_runner_cfg()
    cfg.experiment_name = 'dog27_backflip_tuck'
    return cfg
