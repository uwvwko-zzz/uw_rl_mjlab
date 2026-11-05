"""Terrain-independent lateral sampling with retained dedicated stair courses."""
from dataclasses import dataclass
import torch
from .commands import TravelVelocityCommand
from .stairs import StairVelocityCommand, StairVelocityCommandCfg, stair_mask
from .lateral_patch import flat_lateral_tracking


class MultiTerrainCommand(StairVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stair_forward_episode = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

    def _resample_command(self, env_ids):
        # Bypass the stair-only forward overwrite, retaining travel accounting.
        TravelVelocityCommand._resample_command(self, env_ids)
        self.stair_forward_episode[env_ids] = False
        if not self.cfg.stair_sampling:
            return
        moving = ~self.is_standing_env[env_ids]
        stairs = stair_mask(self._env)[env_ids]
        draw = torch.rand(len(env_ids), device=self.device)
        pure = moving & (draw < self.cfg.lateral_fraction)
        course = moving & stairs & (draw >= self.cfg.lateral_fraction)
        course &= draw < self.cfg.lateral_fraction + self.cfg.stair_forward_fraction
        ids = env_ids[pure]
        self.raw_command[ids] = 0.
        magnitude = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.lateral_speed)
        sign = torch.where(torch.rand(len(ids), device=self.device) < .5, -1., 1.)
        self.raw_command[ids, 1] = magnitude * sign
        ids = env_ids[course]
        self.raw_command[ids] = 0.
        self.raw_command[ids, 0] = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.stair_speed_range)
        self.stair_forward_episode[ids] = True
        self.is_world_env[env_ids] = False
        self.is_forward_env[env_ids] = (self.raw_command[env_ids, 1:].abs().sum(-1) == 0) & moving
        self.vel_command_b[env_ids] = self.raw_command[env_ids]
        # Stair episodes keep a single command, so curriculum attribution cannot
        # confuse earlier sideways motion with a later forward-course request.
        self.time_left[env_ids[stairs]] = self._env.max_episode_length_s


@dataclass(kw_only=True)
class MultiTerrainCommandCfg(StairVelocityCommandCfg):
    lateral_fraction: float = .25
    stair_forward_fraction: float = .5
    lateral_speed: tuple[float, float] = (.15, 1.)

    def build(self, env):
        if not 0 <= self.lateral_fraction <= 1 or not 0 <= self.stair_forward_fraction <= 1-self.lateral_fraction:
            raise ValueError("Command fractions must be nonnegative and sum to at most one")
        return MultiTerrainCommand(self, env)


def multiterrain_lateral_tracking(env, command_name, **kwargs):
    reward = flat_lateral_tracking(env, command_name, all_terrains=True,
                                  include_mixed=True, **kwargs)
    c = env.command_manager.get_command(command_name)
    data = env.scene['robot'].data
    active = (c[:, 1].abs() >= .15) & (data.projected_gravity_b[:, 2] < -.85)
    terrain = env.scene.terrain
    masks = [('plane', torch.ones_like(active))]
    if terrain is not None and terrain.cfg.terrain_generator is not None:
        masks = [(name, terrain.terrain_types == i)
                 for i, name in enumerate(terrain.cfg.terrain_generator.sub_terrains)]
    log = env.extras.setdefault('log', {})
    for name, mask in masks:
        selected = active & mask
        count = selected.sum().clamp(min=1)
        log[f'Lateral/{name}/active_count'] = selected.sum().float()
        log[f'Lateral/{name}/signed_speed'] = (
            data.root_link_lin_vel_b[:, 1] * c[:, 1].sign() * selected).sum()/count
        log[f'Lateral/{name}/tracking_error'] = (
            (data.root_link_lin_vel_b[:, 1]-c[:, 1]).abs() * selected).sum()/count
    return reward
