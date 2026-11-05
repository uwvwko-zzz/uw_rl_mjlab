"""Training-only stair curriculum; actor observations and action mapping stay unchanged."""
from dataclasses import dataclass
import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from .commands import TravelVelocityCommand, TravelVelocityCommandCfg
from .constraints import wheel_contact_loss

WHEELS = ('FR_foot_Link', 'FL_foot_Link', 'RR_foot_Link', 'RL_foot_Link')


def stair_mask(env, uphill_only=False):
    terrain = env.scene.terrain
    mask = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    if terrain is None or terrain.cfg.terrain_generator is None:
        return mask
    wanted = ('pyramid_stairs_inv',) if uphill_only else ('pyramid_stairs', 'pyramid_stairs_inv')
    for index, name in enumerate(terrain.cfg.terrain_generator.sub_terrains):
        if name in wanted:
            mask |= terrain.terrain_types == index
    return mask


def moving_on_stairs(env, command_name):
    return stair_mask(env) & (env.command_manager.get_command(command_name).norm(dim=-1) > 0.1)


def stair_height(env, levels=None):
    """mjlab 1.6 uses row / (num_rows - 1), including both endpoints."""
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator
    cfg = gen.sub_terrains['pyramid_stairs_inv']
    level = terrain.terrain_levels if levels is None else levels
    low, high = gen.difficulty_range
    difficulty = low + (high - low) * level.float() / max(gen.num_rows - 1, 1)
    h0, h1 = cfg.step_height_range
    return h0 + difficulty * (h1 - h0)


def stair_geometry(env):
    cfg = env.scene.terrain.cfg.terrain_generator.sub_terrains['pyramid_stairs_inv']
    inner = min(cfg.size) - 2 * cfg.border_width
    rings = max(0, int((inner - cfg.platform_width) / (2 * cfg.step_width)))
    return inner / 2 - rings * cfg.step_width, cfg.step_width, rings


class StairVelocityCommand(TravelVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stair_best_steps = torch.zeros((self.num_envs, 4), device=self.device)
        self.stair_hold = torch.zeros(self.num_envs, device=self.device)
        self.stair_completed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.stair_negotiating = torch.zeros_like(self.stair_completed)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if not self.cfg.stair_sampling:
            return
        selected = env_ids[stair_mask(self._env)[env_ids]]
        if not len(selected):
            return
        # Keep genuine standing samples, including on stairs. Other stair samples
        # get a sustained forward request; no heading feedback or target masking.
        moving = selected[~self.is_standing_env[selected]]
        n = len(moving)
        self.raw_command[moving, 0] = torch.empty(n, device=self.device).uniform_(*self.cfg.stair_speed_range)
        self.raw_command[moving, 1:] = 0.
        advanced = self._env.scene.terrain.terrain_levels[moving] >= self.cfg.stair_mixed_level
        mixed = advanced & (torch.rand(n, device=self.device) < self.cfg.stair_mixed_fraction)
        ids = moving[mixed]
        self.raw_command[ids, 1] = torch.empty(len(ids), device=self.device).uniform_(-0.15, 0.15)
        self.raw_command[ids, 2] = torch.empty(len(ids), device=self.device).uniform_(-0.25, 0.25)
        self.is_world_env[selected] = False
        self.is_forward_env[moving] = ~mixed
        self.vel_command_b[selected] = self.raw_command[selected]
        self.time_left[selected] = self._env.max_episode_length_s

    def reset(self, env_ids):
        extras = super().reset(env_ids)
        self.stair_best_steps[env_ids] = 0.
        self.stair_hold[env_ids] = 0.
        self.stair_completed[env_ids] = False
        self.stair_negotiating[env_ids] = False
        return extras


@dataclass(kw_only=True)
class StairVelocityCommandCfg(TravelVelocityCommandCfg):
    stair_sampling: bool = True
    stair_speed_range: tuple[float, float] = (0.25, 0.65)
    stair_mixed_level: int = 5
    stair_mixed_fraction: float = 0.2

    def build(self, env):
        return StairVelocityCommand(self, env)


def supported_steps(wheel_pos, origins, heights, contact, half_platform, step_width,
                    required_steps=3, wheel_radius=0.0988581266):
    """Count geometrically cleared risers only when a wheel has real contact.

    A front-wheel lift alone, wall contact below the tread, or an airborne jump
    cannot count as a complete climb. All thresholds use the current row height.
    """
    delta = wheel_pos - origins[:, None, :]
    radius = delta[:, :, :2].abs().amax(dim=-1)
    numbers = torch.arange(1, required_steps + 1, device=wheel_pos.device)
    boundaries = half_platform + (numbers - 1) * step_width
    tolerance = torch.minimum(heights * 0.2, heights.new_tensor(0.02))
    clear_xy = radius[:, :, None] >= boundaries + 0.03
    clear_z = delta[:, :, 2, None] >= (
        heights[:, None, None] * numbers + wheel_radius - tolerance[:, None, None])
    steps = (clear_xy & clear_z).sum(-1)
    return steps, steps * contact


class stair_traversal:
    """Once-per-wheel milestone reward and simultaneous, supported completion."""
    def __init__(self, cfg, env):
        self.body_ids = env.scene['robot'].find_bodies(WHEELS, preserve_order=True)[0]
        sensor = env.scene[cfg.params['sensor_name']]
        names = [name.split('/')[-1] for name in sensor.primary_names]
        self.columns = [names.index(name) for name in WHEELS]
        self.num_primary = len(names)
        half, width, rings = stair_geometry(env)
        self.half_platform, self.width, self.rings = half, width, rings
        if rings < cfg.params.get('required_steps', 3):
            raise ValueError('Stair course must contain at least required_steps risers')

    def reset(self, env_ids=None):
        pass  # Episode state lives on the command term and resets with it.

    def __call__(self, env, command_name, sensor_name, required_steps=3, hold_time=0.2):
        term = env.command_manager.get_term(command_name)
        data = env.scene[sensor_name].data
        found = data.found.reshape(env.num_envs, self.num_primary, -1).any(-1)
        force = data.force.reshape(env.num_envs, self.num_primary, -1, 3).norm(dim=-1).amax(-1)
        contact = (found & (torch.nan_to_num(force, nan=0., posinf=0., neginf=0.) > 1.))[:, self.columns]
        robot = env.scene['robot'].data
        wheel_pos = robot.body_link_pos_w[:, self.body_ids]
        steps, supported = supported_steps(wheel_pos,
            env.scene.env_origins, stair_height(env), contact, self.half_platform, self.width, required_steps)
        moving = term.command[:, 0] > 0.1
        active = stair_mask(env, uphill_only=True) & moving & (robot.projected_gravity_b[:, 2] < -0.7)
        radius = (wheel_pos[:, :, :2] - env.scene.env_origins[:, None, :2]).abs().amax(-1)
        edges = self.half_platform + torch.arange(self.rings, device=env.device) * self.width
        near_edge = (radius[:, :, None] - edges).abs().amin(dim=(1, 2)) < 0.14
        # Relief is only for a single necessary swing near a riser with three
        # supporting wheels. Parking and multi-wheel flailing get no relief.
        term.stair_negotiating[:] = active & near_edge & (contact.sum(-1) >= 3)
        candidate = supported.float() * active[:, None]
        gain = (candidate - term.stair_best_steps).clamp(min=0.).mean(-1)
        term.stair_best_steps[:] = torch.maximum(term.stair_best_steps, candidate)
        stable = (robot.projected_gravity_b[:, 1].abs() < 0.2) & (robot.root_link_ang_vel_b.norm(dim=-1) < 1.5)
        complete = active & stable & (steps >= required_steps).all(-1) & (contact.sum(-1) >= 3)
        term.stair_hold[:] = torch.where(complete, term.stair_hold + env.step_dt, 0.)
        term.stair_completed |= term.stair_hold >= hold_time
        # Reward manager multiplies by dt; make milestone value timestep invariant.
        return gain / env.step_dt


def stair_course_completed(env, command_name):
    return env.command_manager.get_term(command_name).stair_completed


def stair_course_levels(env, env_ids, command_name, directional_commands=False):
    terrain = env.scene.terrain
    term = env.command_manager.get_term(command_name)
    old_levels = terrain.terrain_levels[env_ids].clone()
    uphill = stair_mask(env, uphill_only=True)[env_ids]
    if directional_commands:
        uphill = uphill & term.stair_forward_episode[env_ids]
    terminated = getattr(env, 'reset_terminated', torch.zeros(env.num_envs, device=env.device, dtype=torch.bool))[env_ids]
    requested, directed = term.requested_distance[env_ids], term.directed_distance[env_ids]
    eligible = (requested >= 2.) & (term.elapsed[env_ids] >= 0.8 * env.max_episode_length_s)
    success = term.stair_completed[env_ids] & ~terminated
    up = torch.where(uphill, success, eligible & (directed >= 0.7 * requested)) & ~terminated
    down = ((requested >= 1.) & (directed < 0.5 * requested)) | (terminated & (term.elapsed[env_ids] > 0))
    down &= ~up
    # Count before updating levels: otherwise a successful 15 cm episode would
    # incorrectly be reported as a 17.5 cm success.
    log = env.extras.setdefault('log', {})
    heights = stair_height(env, old_levels)
    attempted = uphill & (requested >= 1.)
    for level in range(terrain.cfg.terrain_generator.num_rows):
        selected = attempted & (old_levels == level)
        if selected.any():
            cm = float(stair_height(env, old_levels.new_tensor([level]))[0]) * 100
            key = f'Stairs/height_{cm:04.1f}cm'
            log[key + '/completion_rate'] = success[selected].float().mean()
            log[key + '/episodes'] = selected.sum().float()
    if attempted.any():
        log['Stairs/three_step_completion_rate'] = success[attempted].float().mean()
        log['Stairs/attempted_height_m'] = heights[attempted].mean()
    terrain.update_env_origins(env_ids, up, down)
    for index, name in enumerate(terrain.cfg.terrain_generator.sub_terrains):
        mask = terrain.terrain_types == index
        if mask.any():
            log[f'Curriculum/terrain_{name}/level'] = terrain.terrain_levels[mask].float().mean()
        selected = terrain.terrain_types[env_ids] == index
        if selected.any():
            log[f'Curriculum/terrain_{name}/promotion_rate'] = up[selected].float().mean()
            log[f'Curriculum/terrain_{name}/demotion_rate'] = down[selected].float().mean()
    return terrain.terrain_levels.float().mean()


def stair_orientation_cost(env, command_name, asset_cfg=SceneEntityCfg('robot')):
    gravity = env.scene[asset_cfg.name].data.projected_gravity_b
    negotiating = env.command_manager.get_term(command_name).stair_negotiating
    pitch_scale = torch.where(negotiating, 0.5, 1.)
    return gravity[:, 1].square() + pitch_scale * gravity[:, 0].square()


class stair_contact_loss(wheel_contact_loss):
    def __call__(self, env, sensor_name, wheel_body_names, command_name,
                 command_threshold=0.1, force_threshold=1.0, asset_cfg=SceneEntityCfg('robot')):
        cost = super().__call__(env, sensor_name, wheel_body_names, command_name,
                               command_threshold, force_threshold, asset_cfg)
        negotiating = env.command_manager.get_term(command_name).stair_negotiating
        # Discount at most one missing contact. Every additional airborne wheel
        # keeps its full penalty, even if this term is called with stale flags.
        return cost - torch.where(negotiating, 0.75 * cost.clamp(max=1.), 0.)
