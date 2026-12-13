from ...gap_platform.mdp import platform


def straight_ascent_cost(env):
    """Keep a straight-forward command pointed into the platform face."""
    robot = env.scene["robot"].data
    vx, vy, yaw = env.command_manager.get_command("twist").unbind(1)
    straight = (vx > 0.10) & (vy.abs() < 0.04) & (yaw.abs() < 0.08)
    x = robot.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
    state = platform.update(env)
    approach = (x > platform.EDGE_X - 1.25) & (x < platform.EDGE_X + 0.85)
    unfinished = (state["done"] == 0.0) & (approach | (state["attempt"] > 0.0))
    heading_error = 1.0 - robot.heading_w.cos()
    # Keep room for a short backward weight shift during a climb.
    retreat = (-robot.root_link_lin_vel_w[:, 0] - 0.10).clamp(0.0, 0.50)
    return (straight & unfinished) * (heading_error + retreat)
