"""Native standing backflip with soft leg constraints from scratch."""

import math

import torch
from mjlab.managers import MetricsTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from .backflip_clearance_env_cfg import clearance_term, dog27_backflip_clearance_env_cfg
from .backflip_contact_env_cfg import contact_term, dog27_backflip_contact_runner_cfg
from .side_flip_env_cfg import FLIGHT, IDLE

RAMP_STEPS = 24 * 1500


def front_fold(angles, turn):
    """Signed flexion in FR, FL, RR, RL order. No benefit for straightening rear legs."""
    fr, fl, rr, rl = angles.unbind(1)
    front = torch.minimum(-fr, fl)
    rear = (rr - rl) * .5
    # Saturating cue, not a joint target. Fade before the inverted phase.
    bend = ((front - .2) / .65).clamp(0., 1.)
    lead = ((front - rear.clamp_min(.2)) / .2).clamp(0., 1.)
    window = ((math.pi / 2 - turn) / math.radians(30.)).clamp(0., 1.)
    return window * bend * (.75 + .25 * lead)


def fold_term(env, name, legs, wheels, calves):
    cmd = env.command_manager.get_term('side_roll')
    terms = cmd.sample(legs, wheels)
    if name in terms:
        return terms[name]
    active = (cmd.phase != IDLE) & ~cmd.failed
    flight = active & (cmd.phase == FLIGHT) & ~terms['touchdown']
    ramp = min(env.common_step_counter / RAMP_STEPS, 1.) if cmd.cfg.automatic else 1.
    strength = .2 + .8 * ramp
    def peak(sensor):
        return env.scene[sensor].data.force_history.norm(dim=-1).flatten(1).amax(1)

    cross = torch.maximum(peak('cross_FR'), peak('cross_FL'))
    for key, force in (('cross_leg', cross), ('calf_base', peak('calf_base'))):
        terms[key + '_impact'] = active * strength * ((force - 5.) / 100.).clamp(0., 1.)
        terms['flight_' + key + '_hit'] = (flight & (force > 5.)).float()
    angles = env.scene['robot'].data.joint_pos[:, calves.joint_ids]
    clear = peak('backflip_self') <= 5.
    terms['front_fold'] = (flight * clear * terms['progress'].clamp_min(0.)
                           * front_fold(angles, cmd.rotation))
    return terms[name]


def dog27_backflip_fold_env_cfg(play=False):
    cfg = dog27_backflip_clearance_env_cfg(play=play)
    for item in (*cfg.rewards.values(), *cfg.metrics.values()):
        if item.func is contact_term:
            item.params['mature'] = False
        if item.func is clearance_term:
            item.params['ramp_steps'] = RAMP_STEPS
    # Separate diagonal sensors so same-side hits are never counted twice.
    for front, rear in (('FR', 'RL'), ('FL', 'RR')):
        cfg.scene.sensors += (ContactSensorCfg(
            name='cross_' + front,
            primary=ContactMatch(mode='subtree', pattern=front + '_hip', entity='robot'),
            secondary=ContactMatch(mode='subtree', pattern=rear + '_hip', entity='robot'),
            fields=('found', 'force'), reduce='maxforce', num_slots=1,
            history_length=cfg.decimation,
        ),)
    cfg.scene.sensors += (ContactSensorCfg(
        name='calf_base',
        primary=ContactMatch(mode='body', pattern='.*_calf', entity='robot'),
        secondary=ContactMatch(mode='body', pattern='base_link', entity='robot'),
        fields=('found', 'force'), reduce='maxforce', num_slots=1,
        history_length=cfg.decimation,
    ),)
    calves = tuple(leg + '_calf_joint' for leg in ('FR', 'FL', 'RR', 'RL'))
    params = {**cfg.rewards['stand'].params,
              'calves': SceneEntityCfg('robot', joint_names=calves, preserve_order=True)}
    for name, weight in (('front_fold', 3.), ('cross_leg_impact', -12.), ('calf_base_impact', -10.)):
        cfg.rewards[name] = RewardTermCfg(func=fold_term, weight=weight, params={**params, 'name': name})
    for name in ('flight_cross_leg_hit', 'flight_calf_base_hit'):
        cfg.metrics[name] = MetricsTermCfg(func=fold_term, reduce='max', params={**params, 'name': name})
    return cfg


def dog27_backflip_fold_runner_cfg():
    cfg = dog27_backflip_contact_runner_cfg()
    cfg.experiment_name = 'dog27_backflip_fold'
    return cfg
