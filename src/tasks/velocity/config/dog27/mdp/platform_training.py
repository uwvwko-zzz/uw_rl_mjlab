"""Teacher-only maneuver commands, dismount rewards and split height curriculum."""
from dataclasses import dataclass

import torch
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from . import platform


class PlatformCommand(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        draw = torch.rand(len(env_ids), device=self.device)
        turning = ~self.is_standing_env[env_ids] & (draw < .25)
        lateral = ~self.is_standing_env[env_ids] & (draw >= .25) & (draw < .50)
        for mask, axis, low, high in ((turning, 2, .25, .80), (lateral, 1, .10, .30)):
            ids = env_ids[mask]
            value = self.vel_command_b[ids, axis]
            sign = torch.where(value >= 0., 1., -1.)
            self.vel_command_b[ids] = 0.
            self.vel_command_b[ids, axis] = sign * torch.empty_like(value).uniform_(low, high)


@dataclass(kw_only=True)
class PlatformCommandCfg(UniformVelocityCommandCfg):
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


def descent_state(env):
    if not hasattr(env, '_platform_descent'):
        env._platform_descent = {k: torch.zeros(env.num_envs, device=env.device)
                                 for k in ('attempt','hold','done','pulse','best','progress','landing')}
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
    for k in ('attempt','hold','done','pulse','best','progress','landing'):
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
    return (.60*s['progress'] + 2.*s['pulse'])/env.step_dt - .5*s['landing']


def descended(env):
    return update_descent(env)['done']


def curriculum(env, env_ids):
    up, down = platform.update(env), update_descent(env)
    is_down = platform.descent_mask(env)
    terrain = env.scene.terrain
    before = terrain.terrain_levels[env_ids]
    success = torch.where(is_down[env_ids], down['done'][env_ids], up['done'][env_ids]) > 0
    attempt = torch.where(is_down[env_ids], down['attempt'][env_ids], up['attempt'][env_ids])
    failure = ~success & (attempt >= .15)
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
            f'{prefix}_evaluated_episodes': count.float(),
            f'{prefix}_success_rate': (success&subset).sum()/count.clamp_min(1),
        })
    return stats
