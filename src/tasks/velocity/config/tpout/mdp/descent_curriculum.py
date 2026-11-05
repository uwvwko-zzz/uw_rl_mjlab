"""Descending-stair curriculum for the staged-stability baseline.

No reward shaping or action changes. Progress is simulator-only episode state.
"""
from dataclasses import dataclass
import torch
from .multiterrain import MultiTerrainCommand, MultiTerrainCommandCfg
from .stairs import WHEELS, stair_course_levels


def descent_geometry(generator):
    cfg = generator.sub_terrains['pyramid_stairs']
    inner = min(generator.size) - 2 * cfg.border_width
    rings = max(0, int((inner - cfg.platform_width) / (2 * cfg.step_width)))
    # The positive pyramid has one more drop from its outer tread to the border.
    return inner / 2 - rings * cfg.step_width, cfg.step_width, rings + 1


def landed_descent_steps(wheel_pos, origins, heights, contact, half, width, count,
                         wheel_radius=.0988581266):
    """A contacted wheel must be past a riser AND at that tread's height.

    Reject wall contact, airborne wheels and falling below the expected surface.
    Square radius works for forward, backward, lateral and diagonal approaches.
    """
    delta = wheel_pos - origins[:, None, :]
    radius = delta[..., :2].abs().amax(-1)
    numbers = torch.arange(1, count + 1, device=wheel_pos.device)
    boundaries = half + (numbers - 1) * width
    geometrical_steps = (radius[..., None] >= boundaries + .03).sum(-1)
    expected_z = wheel_radius - geometrical_steps * heights[:, None]
    tolerance = torch.minimum(heights * .3, heights.new_tensor(.025))
    on_tread = (delta[..., 2] - expected_z).abs() <= tolerance[:, None]
    return geometrical_steps * (contact & on_tread)


class DescentCourseCommand(MultiTerrainCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        gen = env.scene.terrain.cfg.terrain_generator
        self.down_mask = env.scene.terrain.terrain_types == list(gen.sub_terrains).index('pyramid_stairs')
        self.half, self.width, self.drop_count = descent_geometry(gen)
        self.wheel_ids = self.robot.find_bodies(WHEELS, preserve_order=True)[0]
        sensor = env.scene['wheel_ground_contact']
        names = [n.split('/')[-1] for n in sensor.primary_names]
        self.contact_columns = [names.index(n) for n in WHEELS]
        self.num_primary = len(names)
        self.descent_hold = torch.zeros(self.num_envs, device=self.device)
        self.descent_completed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.descent_best_steps = torch.zeros(self.num_envs, device=self.device)
        self.descent_upright_time = torch.zeros(self.num_envs, device=self.device)

    def reset(self, env_ids):
        extras = super().reset(env_ids)
        for value in (self.descent_hold, self.descent_completed,
                      self.descent_best_steps, self.descent_upright_time):
            value[env_ids] = 0
        return extras

    def required_drops(self):
        # 5 cm: three drops; 7.5 cm: four; 10 cm and above: whole staircase.
        levels = self._env.scene.terrain.terrain_levels
        return torch.where(levels < 2, levels + 3, self.drop_count).clamp(max=self.drop_count)

    def observe_descent(self, dt, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        terrain = self._env.scene.terrain
        gen = terrain.cfg.terrain_generator
        lo, hi = gen.difficulty_range
        d = lo + (hi - lo) * terrain.terrain_levels.float() / max(gen.num_rows - 1, 1)
        h0, h1 = gen.sub_terrains['pyramid_stairs'].step_height_range
        heights = h0 + d * (h1 - h0)
        sensor = self._env.scene['wheel_ground_contact'].data
        found = sensor.found.reshape(self.num_envs, self.num_primary, -1).any(-1)
        force = sensor.force.reshape(self.num_envs, self.num_primary, -1, 3).norm(dim=-1).amax(-1)
        contacts = (found & (torch.nan_to_num(force, nan=0., posinf=0., neginf=0.) > 1.))[:, self.contact_columns]
        data = self.robot.data
        steps = landed_descent_steps(data.body_link_pos_w[:, self.wheel_ids],
            self._env.scene.env_origins, heights, contacts, self.half, self.width, self.drop_count)
        upright = data.projected_gravity_b[:, 2] < -.85
        moving = self.command[:, :2].norm(dim=-1) > .1
        stable = upright & (data.root_link_ang_vel_b.norm(dim=-1) < 1.5)
        # All four wheels must be supported on lower treads simultaneously.
        complete = self.down_mask & moving & stable & (steps >= self.required_drops()[:, None]).all(-1)
        step_dt = torch.as_tensor(dt, device=self.device)
        if step_dt.ndim: step_dt = step_dt[ids]
        self.descent_hold[ids] = torch.where(complete[ids], self.descent_hold[ids] + step_dt, 0.)
        self.descent_completed[ids] |= self.descent_hold[ids] >= .2
        self.descent_upright_time[ids] += upright[ids] * step_dt
        self.descent_best_steps[ids] = torch.maximum(self.descent_best_steps[ids], steps[ids].amin(-1).float())

    def compute(self, dt, env_ids=None):
        self.observe_descent(dt, env_ids)
        super().compute(dt, env_ids)


@dataclass(kw_only=True)
class DescentCourseCommandCfg(MultiTerrainCommandCfg):
    def build(self, env):
        if not 0 <= self.lateral_fraction <= 1 or not 0 <= self.stair_forward_fraction <= 1 - self.lateral_fraction:
            raise ValueError('Command fractions must be nonnegative and sum to at most one')
        return DescentCourseCommand(self, env)


def descent_course_levels(env, env_ids, command_name, directional_commands=True):
    """Keep the baseline curriculum on every other terrain; grade real descents."""
    term = env.command_manager.get_term(command_name)
    terrain = env.scene.terrain
    down_ids = env_ids[term.down_mask[env_ids]]
    other_ids = env_ids[~term.down_mask[env_ids]]
    if len(other_ids):
        stair_course_levels(env, other_ids, command_name, directional_commands)
    if not len(down_ids):
        return terrain.terrain_levels.float().mean()
    ids = down_ids
    old_levels = terrain.terrain_levels[ids].clone()
    terminated = getattr(env, 'reset_terminated', torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))[ids]
    requested, directed, elapsed = term.requested_distance[ids], term.directed_distance[ids], term.elapsed[ids]
    eligible = (requested >= 2.) & (elapsed >= .8 * env.max_episode_length_s)
    upright_fraction = term.descent_upright_time[ids] / elapsed.clamp(min=1e-6)
    upright_now = env.scene['robot'].data.projected_gravity_b[ids, 2] < -.85
    success = eligible & term.descent_completed[ids] & (directed >= .7 * requested)
    success &= ~terminated & upright_now & (upright_fraction >= .85)
    demote = ((requested >= 1.) & (directed < .5 * requested)) | (terminated & (elapsed > 0.))
    demote &= ~success
    # Successful final-level descents stay at 20 cm instead of random wrapping.
    promote = success & (old_levels < terrain.cfg.terrain_generator.num_rows - 1)
    terrain.update_env_origins(ids, promote, demote)
    log = env.extras.setdefault('log', {})
    attempted = requested >= 1.
    for level in range(terrain.cfg.terrain_generator.num_rows):
        selected = attempted & (old_levels == level)
        if selected.any():
            key = f'Descent/level_{level}'
            log[key + '/episodes'] = selected.sum().float()
            log[key + '/success_rate'] = success[selected].float().mean()
            log[key + '/failure_rate'] = terminated[selected].float().mean()
            log[key + '/landed_steps'] = term.descent_best_steps[ids][selected].mean()
    log['Curriculum/terrain_pyramid_stairs/level'] = terrain.terrain_levels[term.down_mask].float().mean()
    log['Curriculum/terrain_pyramid_stairs/promotion_rate'] = promote.float().mean()
    log['Curriculum/terrain_pyramid_stairs/demotion_rate'] = demote.float().mean()
    return terrain.terrain_levels.float().mean()
