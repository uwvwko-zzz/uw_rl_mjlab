"""Raised-platform geometry and contact-based Dog27 ascent curriculum."""
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.envs.mdp import reset_root_state_uniform
from mjlab.sensor import GridPatternCfg
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

MIN_HEIGHT, MAX_HEIGHT = .10, .80
LEVELS = 15
TEACHER_MAX_HEIGHT = 1.
TEACHER_LEVELS = 19
EDGE_X = 1.
WHEEL_RADIUS = .097
HOLD_S = .10
LIFT_GUIDANCE_START = .20
LIFT_GUIDANCE_FULL = .50
LIFT_EDGE_DISTANCE = .18


@dataclass
class RaisedPlatformScan(GridPatternCfg):
    """Raise ray origins in world Z under the yaw-aligned scanner."""
    origin_height: float = .90

    def generate_rays(self, mj_model, device):
        offsets, directions = super().generate_rays(mj_model, device)
        offsets[:, 2] = self.origin_height
        return offsets, directions


@dataclass(kw_only=True)
class PlatformTerrainCfg(SubTerrainCfg):
    flat: bool = False
    fixed_height: float | None = None
    max_height: float = MAX_HEIGHT

    def function(self, difficulty, spec, rng):
        body = spec.body('terrain')
        floor = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                              pos=[4., 4., -.15], size=[4., 4., .15])
        geoms = [TerrainGeometry(geom=floor)]
        if not self.flat:
            height = self.fixed_height
            if height is None:
                height = MIN_HEIGHT + difficulty * (self.max_height - MIN_HEIGHT)
            top = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[6., 4., height / 2], size=[2., 4., height / 2])
            geoms.append(TerrainGeometry(geom=top))
        return TerrainOutput(origin=np.array([3., 4., 0.]), geometries=geoms)


def height(env):
    terrain = env.scene.terrain
    generator = terrain.cfg.terrain_generator
    h = torch.zeros(env.num_envs, device=env.device)
    for col, (name, tile) in enumerate(generator.sub_terrains.items()):
        if name not in ('platform', 'descent'):
            continue
        value = tile.fixed_height
        if value is None:
            value = MIN_HEIGHT + terrain.terrain_levels * (
                (tile.max_height - MIN_HEIGHT) / max(1, generator.num_rows - 1))
        h += (terrain.terrain_types == col) * value
    return h


def descent_mask(env):
    terrain = env.scene.terrain
    names = tuple(terrain.cfg.terrain_generator.sub_terrains)
    return terrain.terrain_types == (names.index('descent') if 'descent' in names else -1)


def edge_observation(env):
    robot = env.scene['robot']
    h = height(env)
    distance = EDGE_X - (robot.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0])
    distance = distance.clamp(-4., 4.) * (h > 0)
    yaw = robot.data.heading_w
    return torch.stack((distance * yaw.cos(), -distance * yaw.sin(), h), dim=1)


def state(env):
    if not hasattr(env, '_platform_state'):
        s = {k: torch.zeros(env.num_envs, device=env.device)
             for k in ('attempt', 'hold', 'front', 'done', 'front_pulse', 'pulse',
                       'best_lift', 'lift_delta', 'rear_seen', 'all_seen', 'max_hold', 'best_rear_lift', 'rear_lift_delta', 'rear_pulse', 'wins', 'losses')}
        s['approach_z'] = torch.full((env.num_envs,), float('nan'), device=env.device)
        s['top_seen'] = torch.zeros((env.num_envs, 4), device=env.device, dtype=torch.bool)
        s['step'] = -1
        s['wheel_ids'], _ = env.scene['robot'].find_bodies(
            ('FR_foot', 'FL_foot', 'RR_foot', 'RL_foot'), preserve_order=True)
        env._platform_state = s
    return env._platform_state


def update(env):
    s = state(env)
    if s['step'] == env.common_step_counter:
        return s
    s['step'] = env.common_step_counter
    robot = env.scene['robot']
    h = height(env)
    wheels = robot.data.body_link_pos_w[:, s['wheel_ids']] - env.scene.env_origins[:, None]
    contact = (env.scene['wheel_ground_contact'].data.found.reshape(env.num_envs, 4, -1) > 0).any(-1)
    # Count top support only, excluding contacts on the vertical face.
    inside = ((wheels[:, :, 0] > EDGE_X + .06) & (wheels[:, :, 0] < 4.9)
              & (wheels[:, :, 1].abs() < 3.75))
    above_top = wheels[:, :, 2] - WHEEL_RADIUS - h[:, None]
    top = contact & inside & (above_top.abs() < .05)
    cmd = env.command_manager.get_command('twist')
    yaw = robot.data.heading_w
    toward = cmd[:, 0] * yaw.cos() - cmd[:, 1] * yaw.sin() > .10
    near = (wheels[:, :2, 0] - EDGE_X).abs().amin(1) < .40
    ascent = (h > 0) & ~descent_mask(env)
    try_climb = ascent & toward & near & (s['done'] == 0) & (env.episode_length_buf > 0)
    s['attempt'][:] += try_climb * env.step_dt
    # Capture the body height on the approach, before the lift reward can activate.
    root_z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    front_edge = EDGE_X - wheels[:, :2, 0].amax(1)
    rear_on_ground = (contact[:, 2:] & (wheels[:, 2:, 0] < EDGE_X - .10)
                      & ((wheels[:, 2:, 2] - WHEEL_RADIUS).abs() < .05)).any(1)
    baseline_valid = torch.isfinite(s['approach_z'])
    arm = try_climb & rear_on_ground & ~baseline_valid & (front_edge >= 0.)
    s['approach_z'][:] = torch.where(arm, root_z, s['approach_z'])
    body_rise = (root_z - torch.where(baseline_valid, s['approach_z'], root_z)).clamp_min(0.)
    front_rise = (wheels[:, :2, 2].amin(1) - WHEEL_RADIUS).clamp_min(0.)
    lift = torch.minimum(front_rise / h.clamp_min(.10),
                         body_rise / (.45 * h.clamp_min(.10))).clamp(max=1.)
    guidance = ((h - LIFT_GUIDANCE_START) / (LIFT_GUIDANCE_FULL - LIFT_GUIDANCE_START)).clamp(0., 1.)
    near_face = (front_edge >= -.04) & (front_edge <= LIFT_EDGE_DISTANCE)
    eligible_lift = try_climb & near_face & rear_on_ground & (s['front'] == 0)
    best = torch.where(eligible_lift, torch.maximum(s['best_lift'], lift * guidance), s['best_lift'])
    s['lift_delta'][:] = best - s['best_lift']
    s['best_lift'][:] = best
    upright = -robot.data.projected_gravity_b[:, 2] > .8
    active = ascent & (s['attempt'] > 0)
    s['front_pulse'][:] = (active & top[:, :2].all(1) & (s['front'] == 0)).float()
    s['front'][:] = torch.maximum(s['front'], s['front_pulse'])
    s['top_seen'] |= active[:, None] & top
    stable = (active & s['top_seen'].all(1) & upright
              & (inside & (above_top > -.05)).all(1))
    rear_lift = ((wheels[:, 2:, 2].amin(1) - WHEEL_RADIUS) / h.clamp_min(.10)).clamp(0., 1.)
    rear_near = (wheels[:, 2:, 0] - EDGE_X).abs().amin(1) < .40
    rear_active = try_climb | (ascent & toward & rear_near & (s['done'] == 0))
    rear_shaping = rear_active & (s['front'] > 0) & (s['rear_seen'] == 0)
    best_rear = torch.where(rear_shaping, torch.maximum(s['best_rear_lift'], rear_lift), s['best_rear_lift'])
    s['rear_lift_delta'][:] = best_rear - s['best_rear_lift']
    s['best_rear_lift'][:] = best_rear
    rear_on_top = active & top[:, 2:].all(1)
    s['rear_pulse'][:] = (rear_on_top & (s['front'] > 0) & (s['rear_seen'] == 0)).float()
    s['rear_seen'][:] = torch.maximum(s['rear_seen'], rear_on_top.float())
    s['all_seen'][:] = torch.maximum(s['all_seen'], (active & top.all(1)).float())
    s['hold'][:] = torch.where(stable, s['hold'] + 1., 0.)
    s['max_hold'][:] = torch.maximum(s['max_hold'], s['hold'])
    s['pulse'][:] = ((s['hold'] >= round(HOLD_S / env.step_dt)) & (s['done'] == 0)).float()
    s['done'][:] = torch.maximum(s['done'], s['pulse'])
    rear_at_edge = wheels[:, 2:, 0].amin(1) < EDGE_X + .06
    climbing = (
        ascent & toward & (cmd[:, 0] > .10) & (front_edge <= .40)
        & rear_at_edge & (s['done'] == 0)
    )
    s['climb_posture_scale'] = guidance * climbing
    s['climb_pitch_scale'] = (
        (h - LIFT_GUIDANCE_START) / (MAX_HEIGHT - LIFT_GUIDANCE_START)
    ).clamp(0., 1.) * climbing
    return s


def ascent_reward(env):
    s = update(env)
    return (.4 * s['lift_delta'] + .6 * s['front_pulse'] + 2. * s['pulse']) / env.step_dt


def rear_ascent_reward(env):
    s = update(env)
    return (.5 * s['rear_lift_delta'] + .75 * s['rear_pulse']) / env.step_dt


def completed(env):
    return update(env)['done']


def front_supported(env):
    return update(env)['front']


def rear_supported(env):
    return update(env)['rear_seen']


def all_supported(env):
    return update(env)['all_seen']


def stable_duration(env):
    return update(env)['max_hold'] * env.step_dt


def boundary(env):
    p = env.scene['robot'].data.root_link_pos_w - env.scene.env_origins
    return (p[:, 0] < -2.75) | (p[:, 0] > 4.75) | (p[:, 1].abs() > 3.5)


def reset(env, env_ids, **kwargs):
    reset_root_state_uniform(env, env_ids, **kwargs)
    clear_state(env, env_ids)


def clear_state(env, env_ids):
    s = state(env)
    s['top_seen'][env_ids] = False
    s['approach_z'][env_ids] = float('nan')
    for k in ('attempt', 'hold', 'front', 'done', 'front_pulse', 'pulse', 'best_lift', 'lift_delta', 'rear_seen', 'all_seen', 'max_hold', 'best_rear_lift', 'rear_lift_delta', 'rear_pulse'):
        s[k][env_ids] = 0.


def curriculum(env, env_ids):
    s = update(env)
    terrain = env.scene.terrain
    before = terrain.terrain_levels[env_ids].clone()
    success = s['done'][env_ids] > 0
    failure = ~success & (s['attempt'][env_ids] >= .15)
    wins, losses = s['wins'][env_ids], s['losses'][env_ids]
    wins = torch.where(success, wins + 1, torch.where(failure, 0., wins))
    losses = torch.where(failure, losses + 1, torch.where(success, 0., losses))
    terrain.update_env_origins(env_ids, (wins >= 2) & (before < LEVELS - 1), (losses >= 3) & (before > 0))
    s['wins'][env_ids] = torch.where(wins >= 2, 0., wins)
    s['losses'][env_ids] = torch.where(losses >= 3, 0., losses)
    h = height(env)
    count = (h > 0).sum().clamp_min(1)
    evaluated = (success | failure).sum()
    return {
        'mean_height_m': h.sum() / count,
        'max_height_m': h.max(),
        'level_80cm_fraction': (h >= MAX_HEIGHT - 1.e-5).sum() / count,
        'evaluated_success_rate': success.sum() / evaluated.clamp_min(1),
        'evaluated_episodes': evaluated.float(),
    }
