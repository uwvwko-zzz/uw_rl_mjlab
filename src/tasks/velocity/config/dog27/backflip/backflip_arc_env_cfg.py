"""Native standing backflip with a collision-checked sagittal tuck reference."""

import math

import torch
from mjlab.managers import MetricsTermCfg, RewardTermCfg, SceneEntityCfg

from src.assets.robots.dog27.dog27_constants import DOG27_LEG_JOINT_NAMES
from .backflip_clean_env_cfg import dog27_backflip_clean_env_cfg, self_contact
from .backflip_contact_env_cfg import contact_term, dog27_backflip_contact_runner_cfg
from ..side_flip.side_flip_env_cfg import FLIGHT, PUSH, body_mass_fractions


# Radians in DOG27_LEG_JOINT_NAMES order. Reproduce with search_backflip_tuck.py.
def mirrored(front, rear):
    return tuple(sign * x for leg in (front, rear) for sign in (1, -1) for x in leg)


START = mirrored((.15, .5, -.25), (.05, -.45, .2))
VIA = mirrored((.46, 1.2, -.65), (.18, -.7, .55))
TUCK = mirrored((.4304, 1.40003, -.92525), (-.01861, -1.54461, .73126))
TUCK_INERTIA = .63438


def turn_estimate(height, vz, momentum, inertia):
    """Ballistic time to a nominal .30 m COM times a two-inertia rate estimate.

    A shaping proxy only. Limb velocities, actual contact geometry and
    off-axis rotation are not modeled. Progress is measured from liftoff.
    """
    duration = (vz + (vz.square() + 19.62 * (height - .30)).clamp_min(0.).sqrt()) / 9.81
    duration = duration.clamp(0., .65)
    transition = duration.clamp_max(.16)
    return momentum.clamp_min(0.) * (transition / inertia.clamp_min(.5)
                                      + (duration - transition) / TUCK_INERTIA)


def arc_term(env, name, legs, wheels, ordered):
    cmd = env.command_manager.get_term('side_roll')
    terms = cmd.sample(legs, wheels)
    if name in terms:
        return terms[name]
    # The shared Contact cache computes whole-body pitch dynamics once.
    contact_term(env, 'liftoff', legs, wheels)
    robot = env.scene['robot'].data
    height = (body_mass_fractions(robot) * robot.body_com_pos_w[:, :, 2]).sum(1)
    height = height - env.scene.env_origins[:, 2]
    launch = (cmd.phase == FLIGHT) & (cmd.flight_time == 0.) & ~cmd.failed
    pitch = cmd.flip_angle(robot.projected_gravity_b)
    rate = cmd.directed_spin(robot.root_link_ang_vel_b)
    nose = torch.exp(-((pitch - math.radians(11.)) / math.radians(16.)).square())
    spin = (rate / 11.).clamp(0., 1.)
    turn = turn_estimate(height, cmd.launch_speed, terms['launch_momentum_kg_m2_s'],
                         terms['launch_inertia_kg_m2'])
    terms['launch_turn_proxy_rad'] = launch * turn
    terms['launch_pitch_deg'] = launch * torch.rad2deg(pitch)
    terms['takeoff_arc'] = launch * (turn / math.tau).clamp(0., 1.) * (
        .35 + .35 * spin + .30 * nose) / env.step_dt
    # Reward the resulting momentum, leaving the contact sequence to PPO.
    support = env.scene['wheel_ground_contact'].data
    supported = (support.found > 0).flatten(1).any(1)
    supported |= support.force_history.norm(dim=-1).flatten(1).amax(1) > 1.
    vz = (body_mass_fractions(robot) * robot.body_com_lin_vel_w[:, :, 2]).sum(1)
    momentum = (terms['pitch_momentum'] / 9.5).clamp(0., 1.)
    terms['pitch_push'] = ((cmd.phase == PUSH) & supported & ~cmd.failed) * (
        vz / 1.6).clamp(0., 1.) * momentum * (.5 + .5 * nose)
    q = robot.joint_pos[:, ordered.joint_ids]
    if not hasattr(cmd, '_arc_poses'):
        cmd._arc_poses = q.new_tensor((START, VIA, TUCK))
    start, via, tuck = cmd._arc_poses
    # A soft target over rotation, never sent to the actuator. Reverse the
    # folding path on exit and hand over to the existing landing rewards.
    fraction = torch.minimum(cmd.rotation / math.radians(100.),
                             (math.radians(315.) - cmd.rotation) / math.radians(75.))
    u = 2. * fraction.clamp(0., 1.)[:, None]
    target = start + u.clamp_max(1.) * (via - start) + (u - 1.).clamp_min(0.) * (tuck - via)
    match = torch.exp(-((q - target) / .65).square().mean(1))
    clear = ~self_contact(env.scene['backflip_self'].data)
    airborne = (cmd.phase == FLIGHT) & ~cmd.failed & ~terms['touchdown']
    terms['arc_pose'] = (airborne & clear & (fraction > 0.)) * match * terms['progress'].clamp_min(0.)
    return terms[name]


def dog27_backflip_arc_env_cfg(play=False):
    cfg = dog27_backflip_clean_env_cfg(play=play)
    params = {**cfg.rewards['stand'].params,
              'ordered': SceneEntityCfg('robot', joint_names=DOG27_LEG_JOINT_NAMES, preserve_order=True)}
    for name, weight in (('takeoff_arc', 5.), ('pitch_push', 5.), ('arc_pose', 5.)):
        cfg.rewards[name] = RewardTermCfg(func=arc_term, weight=weight, params={**params, 'name': name})
    for name in ('launch_turn_proxy_rad', 'launch_pitch_deg'):
        cfg.metrics[name] = MetricsTermCfg(func=arc_term, reduce='sum', params={**params, 'name': name})
    return cfg


def dog27_backflip_arc_runner_cfg():
    cfg = dog27_backflip_contact_runner_cfg()
    cfg.experiment_name = 'dog27_backflip_arc'
    return cfg
