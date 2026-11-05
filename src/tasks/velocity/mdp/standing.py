"""Command-gated standing objectives, opt-in per robot configuration.

Small balance corrections remain possible. Do not freeze actions at zero
command: the policy must learn to stop and recover from perturbations.
"""
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

_DEFAULT = SceneEntityCfg('robot')


def zero_command_drift_cost(env, command_name, linear_scale=.02, yaw_scale=.03,
                            asset_cfg=_DEFAULT):
    """V3 plus a drift cost ONLY for an exactly zero velocity command.

    Pseudo-Huber costs have bounded slopes without clipping away the signal
    at large errors. No standing bonus, pose target, or action override.
    """
    command = env.command_manager.get_command(command_name)
    zero = (command == 0).all(dim=-1)
    data = env.scene[asset_cfg.name].data
    planar_sq = data.root_link_lin_vel_b[:, :2].square().sum(dim=-1)
    yaw_sq = data.root_link_ang_vel_b[:, 2].square()
    cost = (torch.sqrt(1 + planar_sq / linear_scale**2) - 1
            + torch.sqrt(1 + yaw_sq / yaw_scale**2) - 1)
    count = zero.sum().clamp_min(1)
    env.extras['log']['Standing/linear_speed'] = (planar_sq.sqrt()*zero).sum()/count
    env.extras['log']['Standing/yaw_speed'] = (yaw_sq.sqrt()*zero).sum()/count
    env.extras['log']['Standing/sample_fraction'] = zero.float().mean()
    return torch.where(zero, cost, torch.zeros_like(cost))


def standing_mask(env, command_name, command_threshold=.1):
    command = env.command_manager.get_command(command_name)
    return (torch.linalg.vector_norm(command[:, :2], dim=-1) + command[:, 2].abs()) <= command_threshold


def standing_stability(env, command_name, sensor_name, linear_std=.05,
                       angular_std=.10, min_height=.6, command_threshold=.1,
                       asset_cfg=_DEFAULT):
    """Reward an upright, supported robot with near-zero body twist.

    No reward for lying still or floating. Dense velocity score is bounded
    in [0,1], so early exploration cannot create a large unavoidable penalty.
    """
    data = env.scene[asset_cfg.name].data
    mask = standing_mask(env, command_name, command_threshold)
    linear = torch.sum(data.root_link_lin_vel_b.square(), dim=-1)
    angular = torch.sum(data.root_link_ang_vel_b.square(), dim=-1)
    upright = (data.projected_gravity_b[:, 2] < -.9) & (data.root_link_pos_w[:, 2] > min_height)
    contact = env.scene[sensor_name].data.found > 0
    supported = contact.reshape(contact.shape[0], -1).all(dim=-1)
    score = torch.exp(-linear / linear_std**2 - angular / angular_std**2)
    count = mask.float().sum().clamp_min(1)
    env.extras['log']['Standing/linear_speed'] = (linear.sqrt()*mask).sum()/count
    env.extras['log']['Standing/angular_speed'] = (angular.sqrt()*mask).sum()/count
    env.extras['log']['Standing/double_support'] = (supported*mask).float().sum()/count
    env.extras['log']['Standing/sample_fraction'] = mask.float().mean()
    return score * mask * upright * supported


def standing_joint_motion(env, command_name, command_threshold=.1, asset_cfg=_DEFAULT):
    data = env.scene[asset_cfg.name].data
    cost = data.joint_vel[:, asset_cfg.joint_ids].square().mean(dim=-1).clamp(max=4.)
    return cost * standing_mask(env, command_name, command_threshold)


def standing_foot_motion(env, command_name, command_threshold=.1, asset_cfg=_DEFAULT):
    """Penalize all 3D foot motion at rest, including unwanted foot lifting."""
    data = env.scene[asset_cfg.name].data
    cost = data.site_lin_vel_w[:, asset_cfg.site_ids].square().sum(dim=(-2,-1)).clamp(max=1.)
    return cost * standing_mask(env, command_name, command_threshold)


def standing_twist_scores(linear_velocity, angular_velocity, linear_scale=.1, yaw_scale=.2):
    """Separate long-tailed scores: one noisy axis cannot erase all feedback."""
    planar = linear_velocity[:, :2].square().sum(dim=-1)
    yaw = angular_velocity[:, 2].square()
    balance = angular_velocity[:, :2].square().sum(dim=-1) + 4*linear_velocity[:, 2].square()
    return 1/(1+planar/linear_scale**2), 1/(1+yaw/yaw_scale**2), 1/(1+balance/.5**2)


def standing_precision(env, command_name, sensor_name, command_threshold=.1, asset_cfg=_DEFAULT):
    data = env.scene[asset_cfg.name].data
    mask = standing_mask(env, command_name, command_threshold)
    linear, yaw, balance = standing_twist_scores(data.root_link_lin_vel_b, data.root_link_ang_vel_b)
    upright = (data.projected_gravity_b[:, 2] < -.9) & (data.root_link_pos_w[:, 2] > .6)
    contact = env.scene[sensor_name].data.found > 0
    contact = contact.reshape(contact.shape[0], -1)
    # Single support retains 75% of the signal while recovering balance.
    support = .75*contact.any(dim=-1) + .25*contact.all(dim=-1)
    score = (.45*linear + .45*yaw + .10*balance) * upright * support
    count = mask.float().sum().clamp_min(1)
    for name, value in {
        'linear_speed': data.root_link_lin_vel_b[:, :2].norm(dim=-1),
        'yaw_speed': data.root_link_ang_vel_b[:, 2].abs(),
        'linear_score': linear, 'yaw_score': yaw,
        'double_support': contact.all(dim=-1).float(),
    }.items():
        env.extras['log']['Standing/'+name] = (value*mask).sum()/count
    env.extras['log']['Standing/sample_fraction'] = mask.float().mean()
    return score * mask


def standing_drift_cost(env, command_name, command_threshold=.1, asset_cfg=_DEFAULT):
    """Explicit near-zero drift cost, independently for translation and yaw."""
    data = env.scene[asset_cfg.name].data
    planar = data.root_link_lin_vel_b[:, :2].norm(dim=-1)
    yaw = data.root_link_ang_vel_b[:, 2].abs()
    cost = (planar/.1).clamp(max=4) + (yaw/.2).clamp(max=4)
    return cost * standing_mask(env, command_name, command_threshold)
