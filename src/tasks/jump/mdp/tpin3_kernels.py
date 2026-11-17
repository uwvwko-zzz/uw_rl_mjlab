"""TPin3 reward kernels, copied verbatim from the verified Omni-Jump-wu task.

Only the simulator adapter supplies tensors; formulas and masks are unchanged.
Source: legged_gym/envs/{base/legged_robot,w1w/w1w,tpin3/tpin3}.py.
See docs/dog27_tpin3_port.md for robot adaptations and source hashes.
"""
import torch

REWARD_WEIGHTS = {'termination': -50.0,
 'tracking_lin_vel': 7.0,
 'tracking_ang_vel': 3.0,
 'orientation': -8.0,
 'dof_acc': -1e-07,
 'action_rate': -0.02,
 'torques': -2e-06,
 'base_height': -8.0,
 'collision': -5.0,
 'stand_still': -2.0,
 'stance_height': 8.0,
 'jump_height_progress': 20.0,
 'takeoff': 60.0,
 'jump_direction': 0.0,
 'task_max_height': 8.0,
 'jumping': 60.0,
 'velocity_progress': 3.0,
 'wheel_velocity_tracking': 2.0,
 'jump_flight_velocity': 6.0,
 'jump_landing_velocity': 40.0,
 'jump_flight_stability': -4.0,
 'jump_landing_stability': -20.0,
 'post_landing_stability': -6.0,
 'leg_action_excess': -0.05,
 'zero_command_wheel_action': -2.0,
 'zero_command_wheel_velocity': -0.002,
 'zero_command_leg_action': 0.0,
 'zero_command_leg_velocity': -0.01,
 'zero_command_body_motion': -1.0,
 'zero_command_default_pose': -12.0,
 'pre_takeoff_upward_velocity': 20.0,
 'post_landing_flight': -8.0,
 'post_landing_vertical_velocity': -1.5}

REWARD_PARAMETERS = {'only_positive_rewards': False,
 'tracking_sigma': 0.25,
 'soft_dof_pos_limit': 1.0,
 'soft_dof_vel_limit': 1.0,
 'soft_torque_limit': 0.9,
 'base_height_target': 0.49,
 'foot_height_target': 0.0988,
 'max_contact_force': 2000.0,
 'max_height_reward_sigma': 0.05,
 'settled_height_threshold': 0.58,
 'jump_command_threshold': 0.62,
 'jump_height_tolerance': 0.05,
 'termination_height': 0.3,
 'termination_tilt': 0.7,
 'stance_height_sigma': 0.015,
 'stance_tilt_sigma': 0.2,
 'jump_direction_sigma': 0.5,
 'jump_yaw_sigma': 0.3,
 'zero_command_threshold': 0.05,
 'moving_jump_flight_sigma': 0.25,
 'moving_jump_landing_sigma': 0.2,
 'wheel_radius': 0.0988,
 'wheel_forward_signs': [-1.0, 1.0, -1.0, 1.0],
 'wheel_lateral_positions': [0.1229, -0.1229, 0.1229, -0.1209],
 'wheel_velocity_tracking_sigma': 2.0,
 'jump_attitude_rate_weight': 0.2,
 'landing_attitude_rate_weight': 0.25,
 'landing_vertical_velocity_weight': 0.35,
 'default_pose_l1_weight': 0.05,
 'leg_action_soft_limit': 2.5}

class TPin3RewardKernels:

    def _reward_orientation(self):
        # Penalize non flat Base orientation
        #print("orientation reward value is: ", torch.exp(self.projected_gravity[:, 0]))
        #return torch.exp(self.projected_gravity[:, 0])
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_torques(self):
        # Penalize torques
        rew = torch.sum(torch.square(self.torques), dim=1)
        #thigh torques:
        #rew[:,[0,3,6,9]] *= 2
        #rew[:,[1,4,7,10]] *= 5
        return rew

    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)

    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_collision(self):
        # Penalize collisions on selected bodies
        return torch.sum(1. * (torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1),
                         dim=1)

    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf

    def _reward_task_max_height(self):
        """Keep scoring the latched apex target after the height pulse ends."""
        error = self.task_max_height - self.jump_height_command
        reward = torch.exp(
            -torch.square(error) / self.cfg.rewards.max_height_reward_sigma
        )
        is_jump = (
            self.jump_height_command
            >= self.cfg.rewards.jump_command_threshold
        )
        return reward * (is_jump & self.was_in_flight).float()

    def _reward_jumping(self):
        """Credit exactly one successful touchdown, never every grounded step."""
        close_to_target = (
            torch.abs(self.task_max_height - self.jump_height_command)
            < self.cfg.rewards.jump_height_tolerance
        )
        is_jump = (
            self.jump_height_command
            >= self.cfg.rewards.jump_command_threshold
        )
        return (self.first_landing_event & close_to_target & is_jump).float()

    def _reward_stand_still(self):
        """Do not penalize wheel rotation while holding the leg posture."""
        standing = self.commands[:, 3] < self.cfg.rewards.jump_command_threshold
        leg_error = torch.sum(
            torch.abs(
                self.dof_pos[:, self.leg_indices]
                - self.default_dof_pos[:, self.leg_indices]
            ),
            dim=1,
        )
        return leg_error * standing

    def _reward_stance_height(self):
        """Dense positive reward for remaining upright before a jump."""
        height_error = torch.square(
            self.root_states[:, 2] - self.commands[:, 3]
        )
        tilt_error = torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)
        reward = torch.exp(
            -height_error / self.cfg.rewards.stance_height_sigma
            -tilt_error / self.cfg.rewards.stance_tilt_sigma
        )
        is_stance = self.commands[:, 3] < self.cfg.rewards.jump_command_threshold
        return reward * is_stance.float()

    def _reward_base_height(self):
        """Penalize low/high stance without opposing the commanded jump."""
        error = torch.square(
            self.root_states[:, 2] - self.commands[:, 3]
        )
        is_stance = self.commands[:, 3] < self.cfg.rewards.jump_command_threshold
        return error * is_stance.float()

    def _reward_jump_height_progress(self):
        """Provide a dense bridge from standing to the first true flight.

        Before liftoff this reward exists only while the external-style height
        pulse is active.  After liftoff it follows the latched target through
        the complete first flight.  Consequently standing tall for the rest of
        the episode cannot farm jump reward, but early exploration no longer
        has to discover an all-wheel takeoff before receiving any height signal.
        """
        height_range = torch.clamp(
            self.jump_height_command - self.cfg.rewards.base_height_target,
            min=0.05,
        )
        progress = (
            (self.root_states[:, 2] - self.cfg.rewards.base_height_target)
            / height_range
        ).clamp(min=0.0, max=1.0)
        is_jump = (
            self.jump_height_command
            >= self.cfg.rewards.jump_command_threshold
        )
        active_height_pulse = (
            self.commands[:, 3] >= self.cfg.rewards.jump_command_threshold
        ) & ~self.has_jumped
        learning_window = active_height_pulse | self.first_flight
        return progress * (learning_window & is_jump).float()

    def _reward_takeoff(self):
        """Reward only the first flight belonging to the current command."""
        is_jump_command = (
            self.commands[:, 3] >= self.cfg.rewards.jump_command_threshold
        )
        return (self.first_flight & is_jump_command).float()

    def _reward_jump_direction(self):
        """Track jump direction in the robot body frame.

        Horizontal launch velocity is mostly determined before takeoff, so the
        reward remains active for the complete jump-command phase rather than
        starting only after the robot is already airborne.
        """
        is_jump = self.commands[:, 3] >= self.cfg.rewards.jump_command_threshold
        planar_error = torch.sum(
            torch.square(self.base_lin_vel[:, :2] - self.commands[:, :2]), dim=1
        )
        yaw_error = torch.square(self.base_ang_vel[:, 2] - self.commands[:, 2])
        reward = torch.exp(
            -planar_error / self.cfg.rewards.jump_direction_sigma
            -yaw_error / self.cfg.rewards.jump_yaw_sigma
        )
        return reward * is_jump.float()

    def _reward_pre_takeoff_upward_velocity(self):
        """Dense, non-cyclic shaping toward the first liftoff."""
        is_jump_command = (
            self.commands[:, 3] >= self.cfg.rewards.jump_command_threshold
        )
        before_first_flight = ~self.was_in_flight
        grounded = ~self.mid_air
        # Keep the sign: an up/down bob has approximately zero accumulated
        # reward, while a genuine launch has positive net vertical progress.
        vertical_velocity = torch.clamp(self.base_lin_vel[:, 2], -2.0, 3.0)
        return (
            vertical_velocity
            * (is_jump_command & before_first_flight & grounded).float()
        )

    def _reward_post_landing_flight(self):
        """Penalize bouncing into another flight after the completed landing."""
        return (self.has_jumped & self.mid_air).float()

    def _reward_post_landing_vertical_velocity(self):
        """Damp the first touchdown and the vertical rebound that follows it."""
        return torch.square(self.base_lin_vel[:, 2]) * self.has_jumped.float()

    def _reward_tracking_lin_vel(self):
        """Track planar commands consistently in the robot body frame."""
        error = torch.sum(
            torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1
        )
        reward = torch.exp(-error / self.cfg.rewards.tracking_sigma)
        # Free-flight momentum is handled by jump_flight_velocity. Keeping the
        # ground term off in flight avoids counting the same objective twice.
        return reward * (~self.first_flight).float()

    def _reward_tracking_ang_vel(self):
        """Track yaw-rate commands in the body frame outside free flight."""
        error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        reward = torch.exp(-error / self.cfg.rewards.tracking_sigma)
        return reward * (~self.first_flight).float()

    def _moving_stance_mask(self):
        """Select non-zero planar/yaw commands outside a jump pulse."""
        moving = (
            torch.norm(self.commands[:, :3], dim=1)
            > self.cfg.rewards.zero_command_threshold
        )
        stance = (
            self.commands[:, 3] < self.cfg.rewards.jump_command_threshold
        )
        return moving & stance & ~self.mid_air

    def _reward_velocity_progress(self):
        """Give signed credit for motion in the commanded body direction."""
        progress = (
            self.commands[:, 0] * self.base_lin_vel[:, 0]
            + self.commands[:, 1] * self.base_lin_vel[:, 1]
            + self.commands[:, 2] * self.base_ang_vel[:, 2]
        )
        return torch.clamp(progress, -1.0, 1.0) * self._moving_stance_mask().float()

    def _reward_wheel_velocity_tracking(self):
        """Track wheel qd using TPin3's mirrored left/right joint axes."""
        body_vx = self.commands[:, 0].unsqueeze(1)
        body_wz = self.commands[:, 2].unsqueeze(1)
        target_qd = self.wheel_forward_signs.unsqueeze(0) * (
            body_vx - body_wz * self.wheel_lateral_positions.unsqueeze(0)
        ) / self.cfg.rewards.wheel_radius
        error = torch.mean(
            torch.square(self.dof_vel[:, self.wheel_indices] - target_qd),
            dim=1,
        )
        reward = torch.exp(
            -error / self.cfg.rewards.wheel_velocity_tracking_sigma
        )
        return reward * self._moving_stance_mask().float()

    def _reward_leg_action_excess(self):
        """Penalize only saturated leg targets, retaining normal jump travel."""
        excess = torch.clamp(
            torch.abs(self.actions[:, self.leg_indices])
            - self.cfg.rewards.leg_action_soft_limit,
            min=0.0,
        )
        return torch.sum(torch.square(excess), dim=1)

    def _reward_jump_flight_velocity(self):
        """Preserve the latched planar velocity during the first flight."""
        error = torch.sum(
            torch.square(
                self.jump_velocity_command[:, :2] - self.base_lin_vel[:, :2]
            ),
            dim=1,
        )
        reward = torch.exp(
            -error / self.cfg.rewards.moving_jump_flight_sigma
        )
        return reward * self.first_flight.float()

    def _reward_jump_landing_velocity(self):
        """Reward commanded planar velocity at the first touchdown event."""
        error = torch.sum(
            torch.square(
                self.jump_velocity_command[:, :2] - self.base_lin_vel[:, :2]
            ),
            dim=1,
        )
        reward = torch.exp(
            -error / self.cfg.rewards.moving_jump_landing_sigma
        )
        return reward * self.first_landing_event.float()

    def _roll_pitch_stability_error(self, include_vertical_velocity=False):
        """Return attitude/rate error without penalizing commanded yaw motion."""
        tilt = torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)
        roll_pitch_rate = torch.sum(
            torch.square(self.base_ang_vel[:, :2]), dim=1
        )
        error = tilt + self.cfg.rewards.jump_attitude_rate_weight * roll_pitch_rate
        if include_vertical_velocity:
            error = error + (
                self.cfg.rewards.landing_vertical_velocity_weight
                * torch.square(self.base_lin_vel[:, 2])
            )
        return error

    def _reward_jump_flight_stability(self):
        """Keep the chassis level throughout the first moving-jump flight."""
        return self._roll_pitch_stability_error() * self.first_flight.float()

    def _reward_jump_landing_stability(self):
        """Penalize tilted, rotating or high-vertical-speed first touchdown."""
        tilt = torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)
        roll_pitch_rate = torch.sum(
            torch.square(self.base_ang_vel[:, :2]), dim=1
        )
        error = (
            tilt
            + self.cfg.rewards.landing_attitude_rate_weight * roll_pitch_rate
            + self.cfg.rewards.landing_vertical_velocity_weight
            * torch.square(self.base_lin_vel[:, 2])
        )
        return error * self.first_landing_event.float()

    def _reward_post_landing_stability(self):
        """Recover upright while retaining vx after the first touchdown."""
        landed_and_grounded = self.has_jumped & ~self.mid_air
        return (
            self._roll_pitch_stability_error(include_vertical_velocity=True)
            * landed_and_grounded.float()
        )

    def _zero_motion_stance_mask(self):
        """Select ordinary zero-velocity stance commands, never jump commands."""
        zero_velocity_command = (
            torch.norm(self.commands[:, :3], dim=1)
            <= self.cfg.rewards.zero_command_threshold
        )
        stance_command = (
            self.commands[:, 3] < self.cfg.rewards.jump_command_threshold
        )
        # The height pulse may expire before touchdown. Do not apply standing
        # penalties to the remaining flight phase.
        grounded = ~self.mid_air
        return zero_velocity_command & stance_command & grounded

    def _settled_zero_motion_stance_mask(self):
        """Apply default pose directly, but wait for full contact after a jump."""
        zero_stance = self._zero_motion_stance_mask()
        all_wheels_grounded = torch.all(self.contact_filt, dim=1)
        ordinary_stop = zero_stance & ~self.has_jumped
        recovered_jump = zero_stance & self.has_jumped & all_wheels_grounded
        return ordinary_stop | recovered_jump

    def _reward_zero_command_wheel_action(self):
        """Teach the policy to output zero wheel targets while standing still."""
        wheel_action = self.actions[:, self.wheel_indices]
        penalty = torch.sum(torch.square(wheel_action), dim=1)
        return penalty * self._zero_motion_stance_mask().float()

    def _reward_zero_command_wheel_velocity(self):
        """Suppress residual wheel rotation under a zero motion command."""
        wheel_velocity = self.dof_vel[:, self.wheel_indices]
        penalty = torch.sum(torch.square(wheel_velocity), dim=1)
        return penalty * self._zero_motion_stance_mask().float()

    def _reward_zero_command_leg_action(self):
        """Make zero action/default pose the stable zero-command equilibrium."""
        leg_action = self.actions[:, self.leg_indices]
        penalty = torch.sum(torch.square(leg_action), dim=1)
        return penalty * self._settled_zero_motion_stance_mask().float()

    def _reward_zero_command_leg_velocity(self):
        """Damp the leg limit cycle observed in later training checkpoints."""
        leg_velocity = self.dof_vel[:, self.leg_indices]
        penalty = torch.sum(torch.square(leg_velocity), dim=1)
        return penalty * self._zero_motion_stance_mask().float()

    def _reward_zero_command_body_motion(self):
        """Penalize residual translation and rotation while commanded to stop."""
        linear_motion = torch.sum(torch.square(self.base_lin_vel), dim=1)
        angular_motion = torch.sum(torch.square(self.base_ang_vel), dim=1)
        penalty = linear_motion + angular_motion
        return penalty * self._zero_motion_stance_mask().float()

    def _reward_zero_command_default_pose(self):
        """Hold measured joints, not raw actions, at the mirrored default."""
        pose_error = (
            self.dof_pos[:, self.leg_indices]
            - self.default_dof_pos[:, self.leg_indices]
        )
        # The quadratic term controls large offsets; a small L1 component keeps
        # a useful gradient near zero and removes persistent one-sided bias.
        penalty = torch.sum(
            torch.square(pose_error)
            + self.cfg.rewards.default_pose_l1_weight * torch.abs(pose_error),
            dim=1,
        )
        return penalty * self._settled_zero_motion_stance_mask().float()
