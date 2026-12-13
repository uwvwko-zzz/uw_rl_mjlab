"""Dog27 trench geometry, signed velocity commands and crossing curriculum."""
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

TEACHER_LEVELS = 15
TEACHER_MAX_WIDTH = .80
MIN_WIDTH, MAX_WIDTH = .10, .60
RECOVERY_S = .30
CENTER_X = 1.
DEPTH = .50


@dataclass(kw_only=True)
class GapTerrainCfg(SubTerrainCfg):
    flat: bool = False
    fixed_width: float | None = None
    max_width: float = MAX_WIDTH

    def function(self, difficulty, spec, rng):
        width = self.fixed_width if self.fixed_width is not None else (
            MIN_WIDTH + (self.max_width - MIN_WIDTH) * difficulty
        )
        geoms = []

        def slab(left, right, top):
            geom = spec.body("terrain").add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[(left + right) / 2, 4., top - .3],
                size=[(right - left) / 2, 4., .3],
            )
            geoms.append(TerrainGeometry(geom=geom))

        if self.flat:
            slab(0., 8., 0.)
        else:
            left, right = 4. - width / 2, 4. + width / 2
            slab(0., left, 0.)
            slab(left, right, -DEPTH)
            slab(right, 8., 0.)
        return TerrainOutput(origin=np.array([3., 4., 0.]), geometries=geoms)


class GapCommand(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # Leave standing and forward-biased samples intact; the rest include
        # single-axis examples as well as unmodified mixed commands.
        eligible = ~(self.is_standing_env[env_ids] | self.is_forward_env[env_ids])
        mode = torch.randint(0, 6, (len(env_ids),), device=self.device)
        for axis in range(3):
            ids = env_ids[eligible & (mode == axis)]
            value = self.vel_command_b[ids, axis].clone()
            self.vel_command_b[ids] = 0.
            self.vel_command_b[ids, axis] = value


@dataclass(kw_only=True)
class GapCommandCfg(UniformVelocityCommandCfg):
    def build(self, env):
        return GapCommand(self, env)


def gap_width(env):
    terrain = env.scene.terrain
    generator = terrain.cfg.terrain_generator
    tile = generator.sub_terrains['gap']
    fixed = tile.fixed_width
    if fixed is not None or generator.num_rows == 1:
        width = torch.full((env.num_envs,), tile.max_width if fixed is None else fixed, device=env.device)
    else:
        width = MIN_WIDTH + (tile.max_width - MIN_WIDTH) * terrain.terrain_levels / (generator.num_rows - 1)
    width = width * (terrain.terrain_types == list(generator.sub_terrains).index('gap'))
    return width


def seed_resume_curriculum(env, env_ids=None):
    """Approximate the retired 60 cm run's level histogram at process startup."""
    del env_ids
    terrain = env.scene.terrain
    generator = terrain.cfg.terrain_generator
    columns = tuple(generator.sub_terrains)
    if 'gap' not in columns or generator.num_rows != TEACHER_LEVELS:
        return
    ids = (terrain.terrain_types == columns.index('gap')).nonzero().flatten()
    ids = ids[torch.randperm(len(ids), device=ids.device)]
    split = round(.82 * len(ids))
    terrain.terrain_levels[ids] = 5  # 35 cm
    terrain.terrain_levels[ids[:split]] = 10  # 60 cm
    terrain.env_origins[ids] = terrain.terrain_origins[
        terrain.terrain_levels[ids], terrain.terrain_types[ids]]
    print(f'[gap curriculum] seed 60 cm: {split}, 35 cm: {len(ids)-split}', flush=True)


def edge_observation(env):
    """Privileged edge distances expressed along the robot's body axes."""
    robot = env.scene['robot']
    x = robot.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
    width = gap_width(env)
    heading = robot.data.heading_w
    offsets = torch.stack((CENTER_X - width / 2 - x, CENTER_X + width / 2 - x), dim=1)
    offsets = offsets.clamp(-4., 4.) * (width > 0)[:, None]
    direction = torch.stack((heading.cos(), -heading.sin()), dim=1)
    return torch.cat(((offsets[:, :, None] * direction[:, None]).flatten(1), width[:, None]), dim=1)


def state(env):
    if not hasattr(env, '_gap_state'):
        env._gap_state = {
            k: torch.zeros(env.num_envs, device=env.device)
            for k in ('bank', 'done', 'hold', 'pulse', 'recovery_s', 'attempt', 'wins', 'losses')
        }
        env._gap_state['step'] = -1
        env._gap_state['wheel_ids'], _ = env.scene['robot'].find_bodies(
            ('FR_foot', 'FL_foot', 'RR_foot', 'RL_foot'), preserve_order=True)
    return env._gap_state


def update(env):
    s = state(env)
    if s['step'] == env.common_step_counter:
        return s
    s['step'] = env.common_step_counter
    robot = env.scene['robot']
    width = gap_width(env)
    wheels = robot.data.body_link_pos_w[:, s['wheel_ids']] - env.scene.env_origins[:, None]
    contacts = (env.scene['wheel_ground_contact'].data.found.reshape(env.num_envs, 4, -1) > 0).any(-1)
    supported = (contacts & ((wheels[:, :, 2] - .097).abs() < .06)).all(1)
    x = wheels[:, :, 0] - CENTER_X
    left = (x < -width[:, None] / 2 - .04).all(1)
    right = (x > width[:, None] / 2 + .04).all(1)
    bank = right.float() - left.float()
    eligible = (width > 0) & (env.episode_length_buf > 0)
    within = (wheels[:, :, 1].abs() < 3.75).all(1)
    upright = -robot.data.projected_gravity_b[:, 2] > .8
    valid = eligible & supported & within & upright
    s['bank'][:] = torch.where(valid & (s['bank'] == 0), bank, s['bank'])

    cmd = env.command_manager.get_command('twist')
    heading = robot.data.heading_w
    vx_world = cmd[:, 0] * heading.cos() - cmd[:, 1] * heading.sin()
    approaching = (vx_world * s['bank'] < -.10)
    near = (x.abs() < width[:, None] / 2 + .30).any(1)
    s['attempt'][:] += (eligible & within & near & approaching) * env.step_dt

    # Confirm the opposite bank for three ticks before awarding a crossing.
    landed = valid & (bank * s['bank'] == -1)
    s['hold'][:] = torch.where(landed, s['hold'] + 1, 0.)
    s['pulse'][:] = ((s['hold'] >= 3) & (s['done'] == 0) & (s['attempt'] > 0)).float()
    s['recovery_s'][:] = torch.where(
        s['pulse'] > 0, RECOVERY_S, (s['recovery_s'] - env.step_dt).clamp_min(0.)
    )
    s['done'][:] = torch.maximum(s['done'], s['pulse'])
    return s


def crossing_reward(env):
    return update(env)['pulse'] / env.step_dt


def recovery_cost(env):
    s = update(env)
    robot = env.scene['robot']
    vz = robot.data.root_link_lin_vel_w[:, 2]
    roll_pitch = robot.data.root_link_ang_vel_b[:, :2]
    vertical = (vz / .35).square().clamp(max=1.)
    angular = (roll_pitch / 1.).square().sum(dim=1).clamp(max=1.)
    return (vertical + angular) * (s['recovery_s'] > 1e-6)


def completed(env):
    return update(env)['done']


def lower_floor(env):
    z = env.scene['robot'].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return (gap_width(env) > 0) & (z < .18)


def boundary(env):
    pos = env.scene['robot'].data.root_link_pos_w - env.scene.env_origins
    return (pos[:, 0] < -2.75) | (pos[:, 0] > 4.75) | (pos[:, 1].abs() > 3.5)


def reset(env, env_ids, **kwargs):
    from mjlab.envs.mdp import reset_root_state_uniform
    reset_root_state_uniform(env, env_ids, **kwargs)
    s = state(env)
    for k in ('bank', 'done', 'hold', 'pulse', 'recovery_s', 'attempt'):
        s[k][env_ids] = 0.


def curriculum(env, env_ids):
    s = update(env)
    terrain = env.scene.terrain
    before = terrain.terrain_levels[env_ids].clone()
    has_gap = gap_width(env)[env_ids] > 0
    success = has_gap & (s['done'][env_ids] > 0)
    attempted = has_gap & (s['attempt'][env_ids] >= .15)
    failure = ~success & (attempted | (has_gap & lower_floor(env)[env_ids]))
    wins, losses = s['wins'][env_ids], s['losses'][env_ids]
    wins = torch.where(success, wins + 1, torch.where(failure, 0., wins))
    losses = torch.where(failure, losses + 1, torch.where(success, 0., losses))
    up = (wins >= 2) & (before < terrain.cfg.terrain_generator.num_rows - 1)
    down = (losses >= 3) & (before > 0)
    terrain.update_env_origins(env_ids, up, down)
    s['wins'][env_ids] = torch.where(wins >= 2, 0., wins)
    s['losses'][env_ids] = torch.where(losses >= 3, 0., losses)
    width = gap_width(env)
    mask = width > 0
    return {
        'mean_width_m': width.sum() / mask.sum().clamp_min(1),
        'max_width_m': width.max(),
        'level_80cm_fraction': ((width >= TEACHER_MAX_WIDTH - 1e-5) & mask).sum() / mask.sum().clamp_min(1),
        'evaluated_success_rate': success.sum() / (success | failure).sum().clamp_min(1),
        'evaluated_episodes': (success | failure).sum().float(),
    }
