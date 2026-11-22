"""A 3 m x 0.4 m x 0.1 m bridge and conservative full-tire constraints."""
from dataclasses import dataclass
import mujoco
import numpy as np
import torch
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg

BRIDGE_START = 1.0
BRIDGE_END = 4.0
WIDTH_LIMIT = .4
WHEELS = tuple(f'{leg}_wheel_collision' for leg in ('FR', 'FL', 'RR', 'RL'))


@dataclass(kw_only=True)
class FlatManeuverTerrainCfg(SubTerrainCfg):
    def function(self, difficulty, spec, rng):
        geom = spec.body('terrain').add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(4.,4.,-.05), size=(4.,4.,.05))
        return TerrainOutput(origin=np.array([4.,4.,0.]), geometries=[TerrainGeometry(geom=geom)])


def bridge_mask(env):
    terrain = getattr(env.scene, 'terrain', None)
    if terrain is None:
        return torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    names = list(terrain.cfg.terrain_generator.sub_terrains)
    return terrain.terrain_types == names.index('narrow_bridge')


@dataclass(kw_only=True)
class NarrowBridgeTerrainCfg(SubTerrainCfg):
    fixed_height: float | None = None

    def function(self, difficulty, spec, rng):
        height = self.fixed_height if self.fixed_height is not None else .02 + .08*difficulty
        body = spec.body('terrain')
        floor = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                              pos=(4., 4., -.05), size=(4., 4., .05))
        bridge = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                               pos=(3.5, 4., height/2), size=(1.5, .2, height/2))
        return TerrainOutput(origin=np.array([1., 4., 0.]), geometries=[
            TerrainGeometry(geom=floor),
            TerrainGeometry(geom=bridge, color=(.08, .55, .12, 1.)),
        ])


def bridge_height(env):
    terrain = getattr(env.scene, 'terrain', None)
    if terrain is not None and terrain.cfg.terrain_generator.curriculum:
        height = .02 * (terrain.terrain_levels.float()+1)
    else:
        height = torch.full((env.num_envs,), .1, device=env.device)
    return height * bridge_mask(env)


def cylinder_extent(axle_projection, radius=.097, half_thickness=.0245):
    """Exact support radius of a cylinder along a given unit direction."""
    c = axle_projection.clamp(-1., 1.)
    return radius * (1. - c.square()).clamp_min(0.).sqrt() + half_thickness * c.abs()


def wheel_geometry(env):
    robot = env.scene['robot']
    if not hasattr(env, '_bridge_geom_ids'):
        ids, _ = robot.find_geoms(WHEELS, preserve_order=True)
        env._bridge_geom_ids = robot.indexing.geom_ids[ids]
    ids = env._bridge_geom_ids
    pos = robot.data.data.geom_xpos[:, ids] - env.scene.env_origins[:, None, :]
    # A MuJoCo cylinder's local Z axis is its axle; matrices are row major.
    mat = robot.data.data.geom_xmat[:, ids].reshape(env.num_envs, 4, 3, 3)
    axle = mat[..., :, 2]
    yaw = robot.data.heading_w
    lateral = torch.stack((-yaw.sin(), yaw.cos(), torch.zeros_like(yaw)), -1)
    extent = cylinder_extent((axle * lateral[:, None]).sum(-1))
    center = (pos * lateral[:, None]).sum(-1)
    span = (center + extent).amax(1) - (center - extent).amin(1)
    ey = cylinder_extent(axle[..., 1])
    ez = cylinder_extent(axle[..., 2])
    return pos, span, pos[..., 1] - ey, pos[..., 1] + ey, pos[..., 2] - ez


def bridge_observation(env):
    robot = env.scene['robot']
    pos = robot.data.root_link_pos_w - env.scene.env_origins
    values = torch.stack((BRIDGE_START-pos[:, 0], BRIDGE_END-pos[:, 0],
                          pos[:, 1], robot.data.heading_w, wheel_geometry(env)[1]), -1)
    values[:, :4] *= bridge_mask(env)[:, None]
    return values


def bridge_state(env):
    """Update once per policy step; all four wheels count, including airborne ones."""
    step = env.common_step_counter
    if getattr(env, '_bridge_state_step', None) == step:
        return env._bridge_state
    pos, span, lo, hi, bottom = wheel_geometry(env)
    if not hasattr(env, '_bridge_visited'):
        env._bridge_visited = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        env._bridge_front_visited = torch.zeros_like(env._bridge_visited)
    inside = (lo > -.2).all(1) & (hi < .2).all(1)
    height = bridge_height(env)
    sensor = env.scene['wheel_ground_contact'].data
    contacts = (sensor.found.reshape(env.num_envs, 4, -1) > 0).any(-1)
    supported = contacts.all(1)
    # Tolerance must be smaller than the lowest 2 cm step, so floor contact
    # cannot be mistaken for a completed climb during the curriculum.
    top = ((pos[..., 0] > BRIDGE_START+.05)
           & (pos[..., 0] < BRIDGE_END-.05)
           & ((bottom-height[:, None]).abs() < (.5*height).clamp_max(.015)[:, None])
           & contacts)
    bridge = bridge_mask(env)
    on_bridge = top.all(1) & inside & bridge
    front_on_bridge = top[:, :2].all(1) & inside & bridge
    overlap = ((pos[..., 0] > BRIDGE_START) & (pos[..., 0] < BRIDGE_END)).any(1)
    root = env.scene['robot'].data.root_link_pos_w - env.scene.env_origins
    lane_failure = ((overlap & ~inside)
              | (root[:, 1].abs() > .25) | (root[:, 0] < -.5)
              | ((root[:, 0] > BRIDGE_END+.7) & ~env._bridge_visited))
    flat_failure = (root[:, :2].abs() > 3.5).any(1)
    failed = ((span >= WIDTH_LIMIT) | (bridge & lane_failure) | (~bridge & flat_failure))
    if hasattr(env, '_bridge_width_violation'):
        failed |= env._bridge_width_violation
    front_pulse = front_on_bridge & ~env._bridge_front_visited & ~failed
    all_pulse = on_bridge & ~env._bridge_visited & ~failed
    env._bridge_front_visited |= front_on_bridge & ~failed
    env._bridge_visited |= on_bridge & ~failed
    upright = env.scene['robot'].data.projected_gravity_b[:, 2] < -.85
    done = (bridge & env._bridge_visited & (pos[..., 0] > BRIDGE_END+.05).all(1)
            & (bottom.abs() < .03).all(1) & supported & upright & ~failed)
    env._bridge_state_step = step
    env._bridge_state = (failed, done, span, inside, on_bridge, front_pulse, all_pulse)
    return env._bridge_state


def bridge_failure(env):
    return bridge_state(env)[0]


def bridge_complete(env):
    return bridge_state(env)[1]


def front_climb_reward(env):
    return bridge_state(env)[5]


def all_climb_reward(env):
    return bridge_state(env)[6]


def front_climbed_metric(env):
    bridge_state(env)
    return env._bridge_front_visited.float()


def all_climbed_metric(env):
    bridge_state(env)
    return env._bridge_visited.float()


def bridge_curriculum(env, env_ids):
    """Two consecutive full crossings promote; three failures demote, capped at 10 cm."""
    terrain = env.scene.terrain
    if not hasattr(env, '_bridge_promotion_streak'):
        env._bridge_promotion_streak = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        env._bridge_failure_streak = torch.zeros_like(env._bridge_promotion_streak)
    bridge = bridge_mask(env)
    ids = env_ids[(env.episode_length_buf[env_ids] > 0) & bridge[env_ids]]
    if len(ids):
        success = bridge_complete(env)[ids]
        env.extras.setdefault('log', {})['Bridge/complete_rate_at_reset'] = success.float().mean()
        wins, losses = env._bridge_promotion_streak, env._bridge_failure_streak
        wins[ids] = torch.where(success, wins[ids]+1, 0)
        losses[ids] = torch.where(success, 0, losses[ids]+1)
        up, down = wins[ids] >= 2, losses[ids] >= 3
        levels = (terrain.terrain_levels[ids] + up.long() - down.long()).clamp(0, 4)
        terrain.terrain_levels[ids] = levels
        terrain.env_origins[ids] = terrain.terrain_origins[levels, terrain.terrain_types[ids]]
        changed = ids[up | down]
        wins[changed] = 0
        losses[changed] = 0
    count = bridge.sum().clamp_min(1)
    return {'mean_level': (terrain.terrain_levels.float()*bridge).sum()/count,
            'mean_height_m': bridge_height(env).sum()/count,
            'at_10cm_fraction': ((terrain.terrain_levels == 4) & bridge).sum()/count}


def failure_penalty(env):
    return env.termination_manager.terminated & ~bridge_complete(env)


def reset_bridge(env, env_ids, pose_range, velocity_range):
    reset_root_state_uniform(env, env_ids, pose_range, velocity_range)
    for name in ('_bridge_visited', '_bridge_front_visited',
                 '_bridge_width_violation', '_bridge_width_peak'):
        if hasattr(env, name):
            getattr(env, name)[env_ids] = False
    env._bridge_state_step = None


def monitor_width(env):
    """Latch physics-substep violations (derived geometry has the simulator's FK lag)."""
    span = wheel_geometry(env)[1]
    if not hasattr(env, '_bridge_width_violation'):
        env._bridge_width_violation = torch.zeros_like(span, dtype=torch.bool)
        env._bridge_width_peak = torch.zeros_like(span)
    env._bridge_width_violation |= span >= WIDTH_LIMIT
    env._bridge_width_peak = torch.maximum(env._bridge_width_peak, span)
    return env._bridge_width_peak


def width_metric(env):
    return bridge_state(env)[2]


def width_cost(env):
    # Start correcting at 37 cm, before the 40 cm termination boundary.
    return ((bridge_state(env)[2] - .37).clamp_min(0.) / .03).square()


def alignment_cost(env):
    robot = env.scene['robot']
    y = robot.data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]
    return ((y / .05).square() + (robot.data.heading_w / .15).square()) * bridge_mask(env)


def progress(env):
    robot = env.scene['robot']
    moving = env.command_manager.get_command('twist').norm(dim=-1) > .05
    return bridge_mask(env) * moving * robot.data.root_link_lin_vel_w[:, 0].clamp(-.5, .6)


def stall_cost(env):
    command = env.command_manager.get_command('twist')[:, 0]
    vx = env.scene['robot'].data.root_link_lin_vel_b[:, 0]
    target = .5*command
    deficit = ((target-vx)/target.clamp_min(.05)).clamp(0., 1.)
    return bridge_mask(env) * deficit * (command > .1) * (env.episode_length_buf*env.step_dt > 1.)


def zero_command_mask(env, threshold=.1):
    cmd = env.command_manager.get_command('twist')
    return cmd[:, :2].norm(dim=-1) + cmd[:, 2].abs() <= threshold


def zero_command_joint_velocity(env, asset_cfg, threshold=.1):
    robot = env.scene['robot']
    velocity = robot.data.joint_vel[:, asset_cfg.joint_ids]
    cost = velocity.square().mean(-1)
    mask = zero_command_mask(env, threshold)
    if hasattr(env, 'extras'):
        label = 'wheel' if velocity.shape[-1] == 4 else 'leg'
        env.extras.setdefault('log', {})[f'Still/{label}_rms_rad_s'] = (
            (cost*mask).sum()/mask.sum().clamp_min(1)).sqrt()
    return cost * mask


def zero_command_drift(env, threshold=.1):
    robot = env.scene['robot']
    linear = robot.data.root_link_lin_vel_b.square().sum(-1)/.05**2
    angular = robot.data.root_link_ang_vel_b.square().sum(-1)/.1**2
    mask = zero_command_mask(env, threshold)
    log = env.extras.setdefault('log', {})
    log['Still/sample_fraction'] = mask.float().mean()
    log['Still/linear_speed_m_s'] = (robot.data.root_link_lin_vel_b.norm(dim=-1)*mask).sum()/mask.sum().clamp_min(1)
    log['Still/angular_speed_rad_s'] = (robot.data.root_link_ang_vel_b.norm(dim=-1)*mask).sum()/mask.sum().clamp_min(1)
    return (linear/(1.+linear) + angular/(1.+angular)) * mask


class BridgeManeuverCommand(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        bridge = bridge_mask(self._env)[env_ids]
        ids = env_ids[bridge]
        self.vel_command_b[ids, 0] = .3
        self.vel_command_b[ids, 1:] = 0.
        self.is_standing_env[ids] = torch.rand(len(ids),device=self.device) < .2
        flat = env_ids[~bridge]
        self.is_standing_env[flat] = torch.rand(len(flat),device=self.device) < .4
        pure_turn = flat[torch.rand(len(flat),device=self.device) < .5]
        self.vel_command_b[pure_turn, 0] = 0.
        yaw = self.vel_command_b[flat, 2]
        self.vel_command_b[flat, 2] = torch.where(yaw >= 0., 1., -1.) * yaw.abs().clamp_min(.25)


@dataclass(kw_only=True)
class BridgeManeuverCommandCfg(UniformVelocityCommandCfg):
    def build(self, env):
        return BridgeManeuverCommand(self, env)

