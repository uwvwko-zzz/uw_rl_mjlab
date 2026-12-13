"""Fine-tune a standing Contact policy without changing the policy interface."""

import torch
from mjlab.managers import MetricsTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .backflip_contact_env_cfg import (
    contact_term, dog27_backflip_contact_env_cfg, dog27_backflip_contact_runner_cfg,
)
from .side_flip_env_cfg import FLIGHT, IDLE

PARTS = ('thigh', 'thigh_1', 'thigh_2', 'calf', 'calf_1', 'calf_2')


def wheel_gap(delta, axis, link_rotation, half_size):
    """Lower bound on surface separation along wheel axis and radial direction.

    Opposite links use oriented bounding boxes. The cylinder support radius
    along its axle differs from its tread radius. Negative gaps are proxies,
    never interpreted as measured penetration.
    """
    axial = (delta * axis).sum(-1, keepdim=True)
    radial = delta - axial * axis
    radius = radial.norm(dim=-1, keepdim=True)
    radial_unit = radial / radius.clamp_min(1.e-7)

    def extent(direction):
        local = (link_rotation * direction.unsqueeze(-1)).sum(-2)
        return (local.abs() * half_size).sum(-1)

    end_gap = axial.squeeze(-1).abs() - .0245 - extent(axis)
    rim_gap = radius.squeeze(-1) - .097 - extent(radial_unit)
    return torch.maximum(end_gap, rim_gap)


def clearance_term(env, name, legs, wheels, rims, links, ramp_steps=7200):
    cmd = env.command_manager.get_term('side_roll')
    terms = cmd.sample(legs, wheels)
    if name in terms:
        return terms[name]
    ids = env.scene['robot'].indexing.geom_ids
    wi, li = ids[rims.geom_ids], ids[links.geom_ids]
    data = env.sim.data
    shape = (env.num_envs, 4, len(PARTS))
    delta = data.geom_xpos[:, li].reshape(*shape, 3) - data.geom_xpos[:, wi, None]
    axis = data.geom_xmat[:, wi].reshape(env.num_envs, 4, 1, 3, 3)[..., 2]
    rotation = data.geom_xmat[:, li].reshape(*shape, 3, 3)
    if not hasattr(env, '_backflip_half_size'):
        bounds = torch.as_tensor(env.sim.mj_model.geom_aabb, device=env.device, dtype=delta.dtype)
        env._backflip_half_size = bounds.reshape(-1, 2, 3)[li, 1].reshape(4, len(PARTS), 3)
    gap = wheel_gap(delta, axis, rotation, env._backflip_half_size).amin(-1)
    # Each rim contributes independently so moving contact to another leg costs more.
    active = (cmd.phase != IDLE) & ~cmd.failed
    flight = active & (cmd.phase == FLIGHT) & ~terms['touchdown']
    ramp = min(env.common_step_counter / ramp_steps, 1.) if cmd.cfg.automatic else 1.
    margin = .005 + .010 * ramp
    near = ((margin - gap) / .025).clamp(0., 1.).square()
    terms['rim_clearance'] = active * (.25 + .75 * ramp) * near.sum(1)
    forces = []
    for side in ('R', 'L'):
        history = env.scene['leg_pair_' + side].data.force_history
        force = history.norm(dim=-1).flatten(1).amax(1)
        terms['flight_pair_hit_' + side] = (flight & (force > 5.)).float()
        forces.append(force)
    peak = torch.stack(forces, dim=1).amax(1)
    hit = peak > 5.
    terms['flight_pair_hit'] = (flight & hit).float()
    terms['flight_pair_peak_n'] = flight * peak
    terms['leg_pair_impact'] = active * (.4 + .6 * ramp) * (
        .4 * hit.float() + .6 * (peak / 150.).clamp(0., 1.)
    )
    return terms[name]


def dog27_backflip_clearance_env_cfg(play=False):
    cfg = dog27_backflip_contact_env_cfg(play=play)
    for item in (*cfg.rewards.values(), *cfg.metrics.values()):
        if item.func is contact_term:
            item.params['mature'] = True
    for side in ('R', 'L'):
        cfg.scene.sensors += (ContactSensorCfg(
            name='leg_pair_' + side,
            primary=ContactMatch(mode='subtree', pattern=f'F{side}_hip', entity='robot'),
            secondary=ContactMatch(mode='subtree', pattern=f'R{side}_hip', entity='robot'),
            fields=('found', 'force'), reduce='maxforce', num_slots=1,
            history_length=cfg.decimation,
        ),)
    del cfg.rewards['wheel_leg_proximity']
    del cfg.metrics['peak_wheel_leg_cost']
    cfg.rewards['clean_tuck'].weight = .5
    cfg.rewards['self_impact'].weight = -12.
    rims = tuple(f'{leg}_wheel_collision' for leg in ('FR', 'FL', 'RR', 'RL'))
    links = tuple(f'{leg}_{part}_collision' for leg in ('RR', 'RL', 'FR', 'FL') for part in PARTS)
    params = {
        **cfg.rewards['stand'].params,
        'rims': SceneEntityCfg('robot', geom_names=rims, preserve_order=True),
        'links': SceneEntityCfg('robot', geom_names=links, preserve_order=True),
    }
    for name, weight in (('rim_clearance', -7.), ('leg_pair_impact', -18.)):
        cfg.rewards[name] = RewardTermCfg(func=clearance_term, weight=weight,
                                          params={**params, 'name': name})
    for name in ('flight_pair_hit', 'flight_pair_hit_R', 'flight_pair_hit_L', 'flight_pair_peak_n'):
        cfg.metrics[name] = MetricsTermCfg(func=clearance_term, reduce='max',
                                           params={**params, 'name': name})
    return cfg


def dog27_backflip_clearance_runner_cfg():
    cfg = dog27_backflip_contact_runner_cfg()
    cfg.experiment_name = 'dog27_backflip_clearance'
    cfg.algorithm.learning_rate = 5.e-5
    cfg.algorithm.schedule = 'fixed'
    cfg.algorithm.entropy_coef = .001
    cfg.max_iterations = 1000
    cfg.save_interval = 50
    return cfg


class ClearanceRunner(VelocityOnPolicyRunner):
    """Start the clearance ramp afresh only for a weights-only initialization."""

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg, strict, map_location)
        if load_cfg == {'actor': True, 'critic': True}:
            self.env.unwrapped.common_step_counter = 0
        return infos
