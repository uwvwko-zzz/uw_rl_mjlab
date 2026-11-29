"""Teacher-only maneuver commands, dismount rewards and split height curriculum."""
from dataclasses import dataclass
from math import radians

import torch
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from . import platform


class PlatformCommand(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.course_episode = torch.zeros(env.num_envs, device=self.device, dtype=torch.bool)
        self.course_speed = torch.zeros(env.num_envs, device=self.device)
        self.departure_delay = torch.zeros_like(self.course_speed)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if self.cfg.course_fraction:
            fresh = env_ids[self.command_counter[env_ids] == 0]
            obstacle = platform.height(self._env)[fresh] > 0
            sample = torch.rand(len(fresh), device=self.device) < self.cfg.course_fraction
            self.course_episode[fresh] = obstacle & sample
        dedicated = self.course_episode[env_ids]
        ids = env_ids[dedicated]
        self.time_left[ids] = self._env.max_episode_length_s + 1.
        self.is_standing_env[ids] = False
        self.vel_command_b[ids] = 0.
        self.course_speed[ids] = torch.empty(len(ids), device=self.device).uniform_(.35, .65)
        delay = platform.descent_mask(self._env)[ids] & (torch.rand(len(ids), device=self.device) < .4)
        self.departure_delay[ids] = delay * torch.empty_like(self.course_speed[ids]).uniform_(.8, 1.4)
        self.vel_command_b[ids, 0] = torch.where(delay, 0., self.course_speed[ids])
        draw = torch.rand(len(env_ids), device=self.device)
        turning = ~dedicated & ~self.is_standing_env[env_ids] & (draw < .25)
        lateral = ~dedicated & ~self.is_standing_env[env_ids] & (draw >= .25) & (draw < .50)
        if self.cfg.single_axis_movement:
            longitudinal = env_ids[~dedicated & ~self.is_standing_env[env_ids] & (draw >= .50)]
            self.vel_command_b[longitudinal, 1:] = 0.
        for mask, axis, low, high in ((turning, 2, .25, .80), (lateral, 1, .10, .30)):
            ids = env_ids[mask]
            value = self.vel_command_b[ids, axis]
            sign = torch.where(value >= 0., 1., -1.)
            self.vel_command_b[ids] = 0.
            self.vel_command_b[ids, axis] = sign * torch.empty_like(value).uniform_(low, high)


    def _update_command(self, env_ids=None):
        super()._update_command(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        elapsed = self._env.max_episode_length_s + 1. - self.time_left[ids]
        forward = torch.where(elapsed >= self.departure_delay[ids], self.course_speed[ids], 0.)
        self.vel_command_b[ids, 0] = torch.where(
            self.course_episode[ids], forward, self.vel_command_b[ids, 0])


@dataclass(kw_only=True)
class PlatformCommandCfg(UniformVelocityCommandCfg):
    course_fraction: float = 0.
    single_axis_movement: bool = False

    def build(self, env):
        return PlatformCommand(self, env)


def maneuver_cost(env):
    cmd = env.command_manager.get_command('twist')
    robot = env.scene['robot']
    x, y, yaw = cmd.unbind(1)
    vx, vy = robot.data.root_link_lin_vel_b[:, :2].unbind(1)
    wz = robot.data.root_link_ang_vel_b[:, 2]
    turn = (x.abs() < .02) & (y.abs() < .02) & (yaw.abs() > .10)
    side = (x.abs() < .02) & (yaw.abs() < .02) & (y.abs() > .07)
    turn_error = (vx / .20).square() + (vy / .20).square() + ((wz-yaw) / .40).square()
    side_error = (vx / .20).square() + ((vy-y) / .18).square() + (wz / .40).square()
    return turn * turn_error.clamp(max=4.) + side * side_error.clamp(max=4.)


def straight_ascent_cost(env):
    """Keep a straight-forward command pointed into the platform face."""
    robot = env.scene['robot'].data
    vx, vy, yaw = env.command_manager.get_command('twist').unbind(1)
    straight = (vx > .10) & (vy.abs() < .04) & (yaw.abs() < .08)
    x = robot.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
    state = platform.update(env)
    approach = (x > platform.EDGE_X - 1.25) & (x < platform.EDGE_X + .85)
    unfinished = (state['done'] == 0.) & (approach | (state['attempt'] > 0.))
    heading_error = 1. - robot.heading_w.cos()
    # Keep room for a short backward weight shift during a climb.
    retreat = (-robot.root_link_lin_vel_w[:, 0] - .10).clamp(0., .50)
    return (straight & unfinished) * (heading_error + retreat)


def ascent_orientation_cost(env, asset_cfg):
    robot = env.scene[asset_cfg.name]
    gravity = robot.data.projected_gravity_b
    nose_up = (-gravity[:, 0]).clamp(0., 1.)
    # Successful 80–100 cm replays reached roughly 62–65 degrees nose-up.
    allowance = radians(70.) * platform.update(env)['climb_pitch_scale']
    excess = (nose_up.asin() - allowance).clamp_min(0.).sin()
    return gravity[:, :2].square().sum(1) - (nose_up.square() - excess.square())


def ascent_angular_velocity_cost(env, asset_cfg):
    robot = env.scene[asset_cfg.name]
    wx, wy = robot.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :2].squeeze(1).unbind(1)
    yaw = robot.data.heading_w
    pitch_rate = (wy * yaw.cos() - wx * yaw.sin()).abs()
    allowance = platform.update(env)['climb_posture_scale']  # Up to 1 rad/s.
    excess = (pitch_rate - allowance).clamp_min(0.)
    return (wx.square() + wy.square() - pitch_rate.square() + excess.square()).clamp_min(0.)


def descent_state(env):
    if not hasattr(env, '_platform_descent'):
        env._platform_descent = {k: torch.zeros(env.num_envs, device=env.device)
                                 for k in ('attempt','hold','done','pulse','best','progress','landing','edge_best','edge_progress')}
        env._platform_descent['step'] = -1
    return env._platform_descent


def reset(env, env_ids, **kwargs):
    platform.reset(env, env_ids, **kwargs)
    descent = platform.descent_mask(env)
    ids = env_ids[descent[env_ids]]
    if len(ids):
        robot = env.scene['robot']
        pose = robot.data.default_root_state[ids, :7].clone()
        h = platform.height(env)[ids]
        ranges = kwargs.get('pose_range', {})
        noise = [torch.empty_like(h).uniform_(*ranges.get(key, (0., 0.)))
                 for key in ('x', 'y', 'yaw')]
        pose[:, :3] += env.scene.env_origins[ids]
        pose[:, 0] += 2. + noise[0]
        pose[:, 1] += noise[1]
        pose[:, 2] += h
        zero = torch.zeros_like(h)
        pose[:, 3:7] = quat_mul(pose[:, 3:7], quat_from_euler_xyz(zero, zero, torch.pi + noise[2]))
        robot.write_root_link_pose_to_sim(pose, env_ids=ids)
        robot.write_root_link_velocity_to_sim(robot.data.default_root_state[ids, 7:13], env_ids=ids)
    s = descent_state(env)
    for k in ('attempt','hold','done','pulse','best','progress','landing','edge_best','edge_progress'):
        s[k][env_ids] = 0.


def update_descent(env):
    s = descent_state(env)
    if s['step'] == env.common_step_counter:
        return s
    s['step'] = env.common_step_counter
    robot = env.scene['robot']
    h = platform.height(env)
    wheels = robot.data.body_link_pos_w[:, platform.state(env)['wheel_ids']] - env.scene.env_origins[:, None]
    contact = (env.scene['wheel_ground_contact'].data.found.reshape(env.num_envs, 4, -1)>0).any(-1)
    x = wheels[:, :, 0]
    floor = (x < platform.EDGE_X - .06) & (x > -2.8) & (wheels[:, :, 1].abs() < 3.5)
    clearance = wheels[:, :, 2] - platform.WHEEL_RADIUS
    cmd = env.command_manager.get_command('twist')
    yaw = robot.data.heading_w
    toward = cmd[:, 0]*yaw.cos() - cmd[:, 1]*yaw.sin() < -.10
    near = (x - platform.EDGE_X).abs().amin(1) < .45
    active = platform.descent_mask(env) & (env.episode_length_buf > 0)
    approach = active & toward & near & (s['done'] == 0)
    s['attempt'][:] += approach * env.step_dt
    attempted = active & (s['attempt'] > 0)
    # Small progress before first ground contact: cross the edge, then lower each
    # front wheel. Pay only new best progress while the driver requests descent.
    edge = ((platform.EDGE_X + .22 - x[:, :2]) / .30).clamp(0., 1.)
    lower = ((h[:, None] - clearance[:, :2]) / h[:, None].clamp_min(.10)).clamp(0., 1.)
    edge_value = (.45 * edge + .55 * lower * floor[:, :2]).mean(1)
    guided = attempted & toward & (s['done'] == 0)
    edge_best = torch.where(guided, torch.maximum(s['edge_best'], edge_value), s['edge_best'])
    s['edge_progress'][:] = edge_best - s['edge_best']
    s['edge_best'][:] = edge_best
    grounded = floor & (clearance.abs() < .06) & contact
    progress = grounded.float().mean(1)
    best = torch.where(attempted, torch.maximum(s['best'], progress), s['best'])
    s['progress'][:] = best - s['best']
    s['best'][:] = best
    upright = -robot.data.projected_gravity_b[:, 2] > .8
    stable = attempted & grounded.all(1) & upright
    s['hold'][:] = torch.where(stable, s['hold'] + 1., 0.)
    s['pulse'][:] = ((s['hold'] >= round(.10/env.step_dt)) & (s['done']==0)).float()
    vz = robot.data.root_link_lin_vel_w[:, 2]
    roll_pitch = robot.data.root_link_ang_vel_b[:, :2]
    s['landing'][:] = (attempted & (s['done']==0) & grounded.any(1)) * (
        (vz/.8).square() + roll_pitch.square().sum(1)).clamp(max=3.)
    s['done'][:] = torch.maximum(s['done'], s['pulse'])
    return s


def descent_reward(env):
    s = update_descent(env)
    return (.45*s['edge_progress'] + .60*s['progress'] + 2.*s['pulse'])/env.step_dt - .5*s['landing']


def descended(env):
    return update_descent(env)['done']


def seed_ascent_curriculum(env, env_ids=None, descent_level=0, ascent_top_fraction=0.):
    """Optional starting levels for a checkpoint already tested on 80 cm."""
    del env_ids
    terrain = env.scene.terrain
    generator = terrain.cfg.terrain_generator
    if generator.num_rows != platform.TEACHER_LEVELS or 'descent' not in generator.sub_terrains:
        return
    col = tuple(generator.sub_terrains).index('platform')
    ids = (terrain.terrain_types == col).nonzero().flatten()
    ids = ids[torch.randperm(len(ids), device=ids.device)]
    # Skip the already-mastered low ascent curriculum while retaining a spread.
    levels = terrain.terrain_levels
    levels[ids] = 12  # 70 cm
    levels[ids[:len(ids)//4]] = 10  # 60 cm
    levels[ids[3*len(ids)//4:]] = 14  # 80 cm
    if ascent_top_fraction:
        levels[ids] = 3  # 25 cm
        levels[ids[:round(ascent_top_fraction * len(ids))]] = platform.TEACHER_LEVELS - 1
    terrain.env_origins[ids] = terrain.terrain_origins[levels[ids], terrain.terrain_types[ids]]
    if descent_level:
        down = platform.descent_mask(env).nonzero().flatten()
        levels[down] = descent_level
        terrain.env_origins[down] = terrain.terrain_origins[levels[down], terrain.terrain_types[down]]


def curriculum(env, env_ids):
    up, down = platform.update(env), update_descent(env)
    is_down = platform.descent_mask(env)
    terrain = env.scene.terrain
    before = terrain.terrain_levels[env_ids]
    dedicated = env.command_manager.get_term('twist').course_episode[env_ids]
    success = dedicated & (torch.where(is_down[env_ids], down['done'][env_ids], up['done'][env_ids]) > 0)
    attempt = torch.where(is_down[env_ids], down['attempt'][env_ids], up['attempt'][env_ids])
    failure = dedicated & ~success & (attempt >= .15)
    wins = torch.where(success, up['wins'][env_ids]+1, torch.where(failure, 0., up['wins'][env_ids]))
    losses = torch.where(failure, up['losses'][env_ids]+1, torch.where(success, 0., up['losses'][env_ids]))
    top = terrain.cfg.terrain_generator.num_rows - 1
    terrain.update_env_origins(env_ids, (wins>=2)&(before<top), (losses>=3)&(before>0))
    up['wins'][env_ids] = torch.where(wins>=2, 0., wins)
    up['losses'][env_ids] = torch.where(losses>=3, 0., losses)
    h = platform.height(env)
    stats = {}
    for prefix, mask in (('ascent',(h>0)&~is_down), ('descent',is_down)):
        subset = mask[env_ids]
        count = ((success|failure)&subset).sum()
        stats.update({
            f'{prefix}_mean_height_m': (h*mask).sum()/mask.sum().clamp_min(1),
            f'{prefix}_max_height_m': (h*mask).max(),
            f'{prefix}_level_100cm_fraction': ((h>=platform.TEACHER_MAX_HEIGHT-1.e-5)&mask).sum()/mask.sum().clamp_min(1),
            f'{prefix}_dedicated_episodes': (dedicated&subset).sum().float(),
            f'{prefix}_evaluated_episodes': count.float(),
            f'{prefix}_success_rate': (success&subset).sum()/count.clamp_min(1),
        })
    return stats
