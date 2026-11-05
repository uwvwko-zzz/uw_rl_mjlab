"""Episode travel accounting; velocity requests and observations stay unchanged."""
from dataclasses import dataclass
import torch
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import wrap_to_pi


class TravelVelocityCommand(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.raw_command = torch.zeros_like(self.vel_command_b)
        self.requested_distance = torch.zeros(self.num_envs, device=self.device)
        self.directed_distance = torch.zeros_like(self.requested_distance)
        self.elapsed = torch.zeros_like(self.requested_distance)
        self.max_ascent = torch.zeros_like(self.requested_distance)
        self.max_radius = torch.zeros_like(self.requested_distance)
        self.reference_heading = self.robot.data.heading_w.clone()

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.raw_command[env_ids] = self.vel_command_b[env_ids]
        self.raw_command[env_ids[self.is_standing_env[env_ids]]] = 0.

    def reset(self, env_ids):
        extras = super().reset(env_ids)
        self.reference_heading[env_ids] = self.robot.data.heading_w[env_ids]
        for value in (self.requested_distance, self.directed_distance, self.elapsed,
                      self.max_ascent, self.max_radius):
            value[env_ids] = 0.
        return extras

    def compute(self, dt, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        step_dt = torch.as_tensor(dt, device=self.device)
        if step_dt.ndim:
            step_dt = step_dt[ids]
        speed = torch.linalg.vector_norm(self.vel_command_b[ids, :2], dim=-1)
        direction = self.vel_command_b[ids, :2] / speed[:, None].clamp(min=1e-6)
        progress = (self.robot.data.root_link_lin_vel_b[ids, :2] * direction).sum(-1)
        self.requested_distance[ids] += speed * step_dt
        self.directed_distance[ids] += progress * step_dt
        self.elapsed[ids] += step_dt
        displacement = self.robot.data.root_link_pos_w[ids] - self._env.scene.env_origins[ids]
        ascent = displacement[:, 2] - self.robot.cfg.init_state.pos[2]
        self.max_ascent[ids] = torch.maximum(self.max_ascent[ids], ascent)
        self.max_radius[ids] = torch.maximum(self.max_radius[ids], torch.linalg.vector_norm(displacement[:, :2], dim=-1))
        self.reference_heading[ids] = wrap_to_pi(self.reference_heading[ids] + self.raw_command[ids, 2] * step_dt)
        super().compute(dt, env_ids)
        # The inherited viewer writes joystick values after _update_command.
        # Interpret those values as raw requests, refresh the raw request without applying corrections.
        if self._joystick_enabled is not None and self._joystick_enabled.value:
            idx = self._joystick_get_env_idx()
            self.raw_command[idx] = torch.as_tensor(
                [slider.value for slider in self._joystick_sliders], device=self.device)
            self.is_standing_env[idx] = False
            self._update_command(torch.tensor([idx], device=self.device))

    def _update_command(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.vel_command_b[ids] = self.raw_command[ids]
        super()._update_command(env_ids)


@dataclass(kw_only=True)
class TravelVelocityCommandCfg(UniformVelocityCommandCfg):

    def build(self, env):
        return TravelVelocityCommand(self, env)


def critic_heading_error(env, command_name):
    term = env.command_manager.get_term(command_name)
    return wrap_to_pi(term.reference_heading - term.robot.data.heading_w)[:, None]
