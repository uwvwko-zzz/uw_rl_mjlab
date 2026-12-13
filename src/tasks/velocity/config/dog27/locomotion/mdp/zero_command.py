"""Stillness rewards shared by narrow stance and obstacle tasks."""


def zero_command_mask(env, threshold=0.1):
    cmd = env.command_manager.get_command("twist")
    return cmd[:, :2].norm(dim=-1) + cmd[:, 2].abs() <= threshold


def zero_command_joint_velocity(env, asset_cfg, threshold=0.1):
    robot = env.scene["robot"]
    velocity = robot.data.joint_vel[:, asset_cfg.joint_ids]
    cost = velocity.square().mean(-1)
    mask = zero_command_mask(env, threshold)
    if hasattr(env, "extras"):
        label = "wheel" if velocity.shape[-1] == 4 else "leg"
        env.extras.setdefault("log", {})[f"Still/{label}_rms_rad_s"] = (
            (cost * mask).sum() / mask.sum().clamp_min(1)
        ).sqrt()
    return cost * mask


def zero_command_drift(env, threshold=0.1):
    robot = env.scene["robot"]
    linear = robot.data.root_link_lin_vel_b.square().sum(-1) / 0.05**2
    angular = robot.data.root_link_ang_vel_b.square().sum(-1) / 0.1**2
    mask = zero_command_mask(env, threshold)
    log = env.extras.setdefault("log", {})
    log["Still/sample_fraction"] = mask.float().mean()
    log["Still/linear_speed_m_s"] = (
        robot.data.root_link_lin_vel_b.norm(dim=-1) * mask
    ).sum() / mask.sum().clamp_min(1)
    log["Still/angular_speed_rad_s"] = (
        robot.data.root_link_ang_vel_b.norm(dim=-1) * mask
    ).sum() / mask.sum().clamp_min(1)
    return (linear / (1.0 + linear) + angular / (1.0 + angular)) * mask
