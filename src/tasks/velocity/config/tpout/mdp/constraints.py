"""TPOUT wheel/leg constraints adapted from HIMLoco W1W.

Contact state is matched by body name, never by presumed sensor column order.
Stateful terms clear their history when individual environments reset.
"""
from __future__ import annotations
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

_DEFAULT_ASSET = SceneEntityCfg("robot")


class _FilteredWheelContact:
    def __init__(self, cfg, env):
        sensor = env.scene[cfg.params["sensor_name"]]
        names = [name.split("/")[-1] for name in sensor.primary_names]
        expected = cfg.params["wheel_body_names"]
        self.columns = torch.tensor([names.index(n) for n in expected], device=env.device)
        self.num_primary = len(names)
        self.previous_contact = torch.zeros((env.num_envs, len(expected)), device=env.device, dtype=torch.bool)

    def reset(self, env_ids=None):
        self.previous_contact[slice(None) if env_ids is None else env_ids] = False

    def contact(self, env, sensor_name, force_threshold):
        data = env.scene[sensor_name].data
        found = data.found.reshape(env.num_envs, self.num_primary, -1).any(dim=-1)
        # The sensor may store force in contact coordinates: norm is frame invariant.
        force = data.force.reshape(env.num_envs, self.num_primary, -1, 3)
        magnitude = torch.linalg.vector_norm(force, dim=-1)
        magnitude = torch.nan_to_num(magnitude, nan=0., posinf=0., neginf=0.).amax(dim=-1)
        current = (found & (magnitude > force_threshold))[:, self.columns]
        filtered = current | self.previous_contact
        self.previous_contact.copy_(current)
        return filtered


class wheel_velocity_penalty(_FilteredWheelContact):
    """Zero command: penalize every wheel; moving: penalize only airborne wheels."""
    def __call__(self, env, sensor_name, wheel_body_names, command_name,
                 asset_cfg, command_threshold=0.1, force_threshold=1.0):
        contact = self.contact(env, sensor_name, force_threshold)
        asset = env.scene[asset_cfg.name]
        speed = asset.data.joint_vel[:, asset_cfg.joint_ids].abs()
        command = env.command_manager.get_command(command_name)
        moving = torch.linalg.vector_norm(command[:, :3], dim=-1) > command_threshold
        # Keep the parking constraint active even if a zero-command robot drifts.
        active = torch.where(moving[:, None], ~contact, torch.ones_like(contact))
        return (speed * active).sum(dim=-1)


def parking_base_motion(env, command_name, asset_cfg=_DEFAULT_ASSET, command_threshold=0.1):
    raw = env.command_manager.get_term(command_name).raw_command
    parked = torch.linalg.vector_norm(raw, dim=-1) <= command_threshold
    data = env.scene[asset_cfg.name].data
    return (data.root_link_lin_vel_b.square().sum(-1)
            + 0.5 * data.root_link_ang_vel_b.square().sum(-1)) * parked


def parking_leg_motion(env, command_name, asset_cfg, command_threshold=0.1):
    raw = env.command_manager.get_term(command_name).raw_command
    parked = torch.linalg.vector_norm(raw, dim=-1) <= command_threshold
    return env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids].square().mean(-1) * parked


def parking_wheel_action(env, command_name, command_threshold=0.1):
    raw = env.command_manager.get_term(command_name).raw_command
    parked = torch.linalg.vector_norm(raw, dim=-1) <= command_threshold
    # Penalize raw wheel requests too: a hard target mask alone hides these
    # requests from physics and would otherwise leave them unconstrained.
    return env.action_manager.action[:, 12:].square().sum(-1) * parked


def stable_parking(raw_command, gravity, linear_velocity, angular_velocity, threshold=0.1):
    parked = torch.linalg.vector_norm(raw_command, dim=-1) <= threshold
    upright = (torch.linalg.vector_norm(gravity[:, :2], dim=-1) < 0.2) & (gravity[:, 2] < -0.9)
    calm = (torch.linalg.vector_norm(linear_velocity, dim=-1) < 0.25) & (torch.linalg.vector_norm(angular_velocity, dim=-1) < 1.0)
    return parked & upright & calm


def parking_wheel_velocity(env, command_name, asset_cfg, command_threshold=0.1):
    raw = env.command_manager.get_term(command_name).raw_command
    parked = torch.linalg.vector_norm(raw, dim=-1) <= command_threshold
    return env.scene[asset_cfg.name].data.joint_vel[:,asset_cfg.joint_ids].square().sum(-1) * parked


def parking_leg_action_rate(env, command_name, command_threshold=0.1):
    raw = env.command_manager.get_term(command_name).raw_command
    data = env.scene['robot'].data
    stable = stable_parking(raw, data.projected_gravity_b,
        data.root_link_lin_vel_b, data.root_link_ang_vel_b, command_threshold)
    delta = env.action_manager.action[:, :12] - env.action_manager.prev_action[:, :12]
    return delta.square().sum(-1) * stable


def excessive_leg_action(env, max_hip_action=0.8, max_leg_action=2.0):
    # Position-action actuator order is FL, FR, RL, RR, with hip/thigh/calf per leg.
    limits = env.action_manager.action.new_tensor([max_hip_action, max_leg_action, max_leg_action] * 4)
    return (env.action_manager.action[:, :12].abs() - limits).clamp(min=0.).square().sum(-1)


class wheel_contact_loss(_FilteredWheelContact):
    def __call__(self, env, sensor_name, wheel_body_names, command_name,
                 command_threshold=0.1, force_threshold=1.0,
                 asset_cfg=_DEFAULT_ASSET):
        contact = self.contact(env, sensor_name, force_threshold)
        asset = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        moving = torch.linalg.vector_norm(command[:, :3], dim=-1) > command_threshold
        upright = (-asset.data.projected_gravity_b[:, 2]).clamp(0., .7) / .7
        return (~contact).float().sum(dim=-1) * moving * upright


class filtered_wheel_contact_bonus(_FilteredWheelContact):
    def __call__(self, env, sensor_name, wheel_body_names, force_threshold=1.0):
        return self.contact(env, sensor_name, force_threshold).float().mean(dim=-1)


class contact_aware_wheel_roll_tracking(_FilteredWheelContact):
    """Reward target wheel speed only for grounded wheels, including turn signs."""
    def __call__(self, env, sensor_name, wheel_body_names, command_name,
                 wheel_radius, wheel_track, std, asset_cfg,
                 lateral_fade_speed=0.25, wheel_axis_signs=(1.,-1.,1.,-1.),
                 wheel_side_signs=(1.,-1.,1.,-1.), force_threshold=1.0):
        contact = self.contact(env, sensor_name, force_threshold).float()
        command = env.command_manager.get_command(command_name)
        speed = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
        sides = torch.as_tensor(wheel_side_signs, device=env.device, dtype=speed.dtype)
        axes = torch.as_tensor(wheel_axis_signs, device=env.device, dtype=speed.dtype)
        target = (command[:, :1] + .5 * wheel_track * sides * command[:, 2:3]) / wheel_radius * axes
        count = contact.sum(dim=-1)
        error = ((speed-target).square() * contact).sum(dim=-1) / count.clamp(min=1.)
        lateral_gate = (1.-command[:, 1].abs()/max(lateral_fade_speed, 1e-6)).clamp(0., 1.)
        env.extras["log"]["Metrics/wheel_roll_error_mean"] = error.sqrt().mean()
        return torch.exp(-error/std**2) * lateral_gate * (count > 0)


class action_second_difference:
    """Sum squared action second differences; omit the first two reset samples."""
    def __init__(self, cfg, env):
        self.previous = torch.zeros_like(env.action_manager.action)
        self.older = torch.zeros_like(self.previous)
        self.samples = torch.zeros(env.num_envs, device=env.device, dtype=torch.int64)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.previous[ids] = 0.; self.older[ids] = 0.; self.samples[ids] = 0

    def __call__(self, env):
        action = env.action_manager.action
        cost = (action - 2*self.previous + self.older).square().sum(dim=-1)
        cost *= self.samples >= 2
        self.older.copy_(self.previous)
        self.previous.copy_(action)
        self.samples.add_(1).clamp_(max=2)
        return cost


def joint_torque_cost(env, asset_cfg=_DEFAULT_ASSET):
    """Actual actuator-generated torque in joint space (all 16 TPOUT joints)."""
    asset = env.scene[asset_cfg.name]
    return asset.data.qfrc_actuator[:, asset_cfg.joint_ids].square().sum(dim=-1)


def joint_power_cost(env, asset_cfg=_DEFAULT_ASSET):
    """Absolute mechanical joint power, including braking as in W1W."""
    asset = env.scene[asset_cfg.name]
    torque = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    velocity = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return (torque * velocity).abs().sum(dim=-1)
