"""Balanced stair climbing and body-frame lateral commands."""
from dataclasses import dataclass
import torch
from .stairs import StairVelocityCommand, StairVelocityCommandCfg, stair_mask, stair_contact_loss


class BalancedVelocityCommand(StairVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if not self.cfg.stair_sampling:
            return
        # Preserve standing and the existing sustained stair commands.
        ids = env_ids[~stair_mask(self._env)[env_ids] & ~self.is_standing_env[env_ids]]
        n = len(ids)
        if not n:
            return
        draw = torch.rand(n, device=self.device)
        lateral = ids[draw < self.cfg.pure_lateral_fraction]
        self.raw_command[lateral] = 0.
        speed = torch.empty(len(lateral), device=self.device).uniform_(*self.cfg.lateral_speed_range)
        sign = torch.where(torch.rand(len(lateral), device=self.device) < .5, -1., 1.)
        self.raw_command[lateral, 1] = speed * sign
        # Retain mixed, backward, and turning examples in the remaining samples.
        self.is_world_env[ids] = False
        self.is_forward_env[lateral] = False
        self.vel_command_b[ids] = self.raw_command[ids]
        self.time_left[ids] = torch.empty(n, device=self.device).uniform_(3., 6.)

    def _update_metrics(self):
        super()._update_metrics()
        c = self.command
        active = c[:, 1].abs() >= .15
        for label, mask in [('left', active & (c[:, 1] > 0)),
                            ('right', active & (c[:, 1] < 0))]:
            if mask.any():
                v = self.robot.data.root_link_lin_vel_b[:, 1]
                self._env.extras['log'][f'Lateral/{label}_tracking_error'] = (v[mask]-c[mask, 1]).abs().mean()
                self._env.extras['log'][f'Lateral/{label}_signed_speed'] = (v[mask]*c[mask, 1].sign()).mean()


@dataclass(kw_only=True)
class BalancedVelocityCommandCfg(StairVelocityCommandCfg):
    pure_lateral_fraction: float = .6
    lateral_speed_range: tuple[float, float] = (.2, .5)

    def build(self, env):
        return BalancedVelocityCommand(self, env)


def lateral_tracking(env, command_name):
    """Reward lateral tracking without accepting unintended forward motion."""
    c = env.command_manager.get_command(command_name)
    data = env.scene['robot'].data
    error = data.root_link_lin_vel_b[:, :2] - c[:, :2]
    width = .05 + .5 * c[:, 1].abs()
    upright = (data.projected_gravity_b[:, 2] < -.85).float()
    active = c[:, 1].abs() >= .15
    return torch.exp(-(error / width[:, None]).square().sum(-1)) * active * upright


class lateral_stair_contact_loss(stair_contact_loss):
    def __call__(self, env, sensor_name, wheel_body_names, command_name,
                 command_threshold=.1, force_threshold=1., **kwargs):
        cost = super().__call__(env, sensor_name, wheel_body_names, command_name,
                                command_threshold, force_threshold, **kwargs)
        # The parent updates filtered contact once. Reuse it without a second
        # contact() call, which would consume the previous-step contact history.
        c = env.command_manager.get_command(command_name)
        upright = env.scene['robot'].data.projected_gravity_b[:, 2] < -.85
        lateral = (c[:, 1].abs() >= .15) & ~stair_mask(env) & upright
        # For upright moving robots cost is the filtered missing-wheel count.
        # Only one missing wheel gets relief; two or more keep the full cost.
        eligible = lateral & (cost > 0.) & (cost <= 1.)
        return cost - .75 * cost * eligible
