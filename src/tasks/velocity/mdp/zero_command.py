"""V7: replace V3 velocity bonuses only at exact zero command.

Nonzero-command rewards delegate unchanged to V3. Each zero-command
velocity cost is bounded by 0.5 before dt scaling, including during early
exploration. No action freezing or change to observation/phase semantics.
"""
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from . import rewards as v3

_DEFAULT = SceneEntityCfg('robot')


def _zero(env, command_name):
    return (env.command_manager.get_command(command_name) == 0).all(dim=-1)


def track_linear_velocity(env, std, command_name, asset_cfg=_DEFAULT):
    baseline = v3.track_linear_velocity(env, std, command_name, asset_cfg)
    velocity = env.scene[asset_cfg.name].data.root_link_lin_vel_b
    error = velocity[:, :2].square().sum(-1) + 2 * velocity[:, 2].square()
    cost = -.5 * (error / (error + .05**2))
    zero = _zero(env, command_name)
    count = zero.sum().clamp_min(1)
    yaw = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 2].abs()
    env.extras['log']['Standing/sample_fraction'] = zero.float().mean()
    env.extras['log']['Standing/linear_speed'] = (velocity[:, :2].norm(dim=-1)*zero).sum()/count
    env.extras['log']['Standing/yaw_speed'] = (yaw*zero).sum()/count
    return torch.where(zero, cost, baseline)


def track_angular_velocity(env, std, command_name, asset_cfg=_DEFAULT):
    baseline = v3.track_angular_velocity(env, std, command_name, asset_cfg)
    velocity = env.scene[asset_cfg.name].data.root_link_ang_vel_b
    error = velocity[:, 2].square() + .05 * velocity[:, :2].square().sum(-1)
    cost = -.5 * (error / (error + .10**2))
    return torch.where(_zero(env, command_name), cost, baseline)
