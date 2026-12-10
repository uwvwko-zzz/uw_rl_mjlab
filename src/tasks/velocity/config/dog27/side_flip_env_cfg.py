"""Dog27 standing positive-roll side flip on flat ground."""

import math
from dataclasses import dataclass

import torch
from mjlab.envs import mdp
from mjlab.managers import (
    MetricsTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from src.assets.robots.dog27.dog27_constants import (
    DOG27_LEG_JOINT_NAMES,
    DOG27_WHEEL_JOINT_NAMES,
)
from src.assets.robots.dog27.posture import STAND_BASE_HEIGHT

from .env_cfgs import dog27_flat_blind_env_cfg
from .greeting_env_cfg import GreetingCommand, GreetingCommandCfg
from .recovery_env_cfg import RecoveryPositionAction, RecoveryPositionActionCfg
from .rl_cfg import dog27_blind_ppo_runner_cfg

IDLE, PUSH, FLIGHT, LAND = range(4)
FULL_TURN = math.tau
REFERENCE_FLIGHT_S = 0.64
REFERENCE_ROLL_RATE = FULL_TURN / REFERENCE_FLIGHT_S
PUSH_TIMEOUT_S = 1.25
PRELOAD_S = 0.24
COM_TAKEOFF_TARGET_M_S = 2.0
ROLL_TAKEOFF_TARGET_RAD_S = 16.0
FLIGHT_TIMEOUT_S = 0.95
ATTEMPT_TIMEOUT_S = 3.0


class SideFlipPositionAction(RecoveryPositionAction):
    @property
    def target_position(self):
        return self._safe_target

    def process_actions(self, actions):
        phase = self._env.command_manager.get_term('side_roll').phase
        # Keep standing corrections local to the nominal pose while retaining
        # the full target range for crouching, push-off and midair tucking.
        maneuver = (phase == PUSH) | (phase == FLIGHT)
        scale = torch.where(maneuver, 1., self.cfg.standing_scale)
        super().process_actions(actions * scale[:, None])


@dataclass(kw_only=True)
class SideFlipPositionActionCfg(RecoveryPositionActionCfg):
    standing_scale: float = 0.30
    target_speed: float = math.inf

    def build(self, env):
        return SideFlipPositionAction(self, env)


def roll_angle(gravity):
    return torch.atan2(-gravity[:, 1], -gravity[:, 2])


def body_mass_fractions(robot):
    mass = robot.model.body_mass[:, robot.indexing.body_ids]
    return mass / mass.sum(1, keepdim=True)


def flight_critic_obs(env):
    robot = env.scene['robot'].data
    mass = body_mass_fractions(robot)
    ground_z = env.scene.env_origins[:, 2]
    base_height = robot.root_link_pos_w[:, 2] - ground_z
    com_height = (mass * robot.body_com_pos_w[:, :, 2]).sum(1) - ground_z
    com_velocity = (mass[:, :, None] * robot.body_com_lin_vel_w).sum(1)
    term = env.command_manager.get_term('side_roll')
    elapsed = torch.where(term.phase == FLIGHT, term.flight_time, 0.)
    values = torch.cat((base_height[:, None], com_height[:, None], com_velocity, elapsed[:, None]), dim=1)
    return torch.where(torch.isfinite(values), values, 0.)


class SideFlipCommand(GreetingCommand):
    def flip_angle(self, gravity):
        if self.cfg.rotation_axis == 0:
            return roll_angle(gravity)
        # A nose-up rotation about body -Y moves gravity toward body -X.
        return torch.atan2(-gravity[:, 0], -gravity[:, 2])

    def directed_spin(self, angular_velocity):
        return angular_velocity[:, self.cfg.rotation_axis] * self.cfg.rotation_direction

    gui_title = 'Dog27 侧空翻'
    gui_button = '侧空翻一次'
    duration_s = ATTEMPT_TIMEOUT_S

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if cfg.rotation_axis == 1:
            self.gui_title = 'Dog27 后空翻'
            self.gui_button = '后空翻一次'
        self._command = torch.zeros(self.num_envs, 5, device=self.device)
        self.phase = torch.zeros_like(self.start_step)
        self.seed_turn = torch.zeros_like(self.age)
        self.rotation = torch.zeros_like(self.age)
        self.previous_angle = torch.zeros_like(self.age)
        self.flight_time = torch.zeros_like(self.age)
        self.useful_flight_time = torch.zeros_like(self.age)
        self.stable_time = torch.zeros_like(self.age)
        self.launch_speed = torch.zeros_like(self.age)
        self.launch_root_speed = torch.zeros_like(self.age)
        self.push_peak_vz = torch.zeros_like(self.age)
        self.push_depth = torch.zeros_like(self.age)
        self.launch_spin = torch.zeros_like(self.age)
        self.landing_turn = torch.zeros_like(self.age)
        self.ever_supported = torch.zeros_like(self.phase, dtype=torch.bool)
        self.standing_attempt = torch.zeros_like(self.ever_supported)
        self.failed = torch.zeros_like(self.ever_supported)
        self.completed = torch.zeros_like(self.ever_supported)
        self._sample_step = -1

    def reset(self, env_ids):
        self.phase[env_ids] = IDLE
        for state in (
            self.rotation, self.previous_angle, self.flight_time, self.useful_flight_time, self.stable_time,
            self.launch_speed, self.launch_root_speed, self.push_peak_vz, self.push_depth,
            self.launch_spin, self.landing_turn,
            self.ever_supported, self.standing_attempt, self.failed, self.completed,
        ):
            state[env_ids] = 0
        extras = super().reset(env_ids)
        seeded = env_ids[self.seed_turn[env_ids] > 0.]
        # Reset events run before the command manager and episode counter reset.
        self.start_step[seeded] = 0
        self.phase[seeded] = FLIGHT
        self.rotation[seeded] = self.seed_turn[seeded]
        self.previous_angle[seeded] = (self.seed_turn[seeded] + math.pi) % FULL_TURN - math.pi
        return extras

    def _resample_command(self, env_ids):
        if self.cfg.automatic:
            first = self.command_counter[env_ids] == 0
            initial = env_ids[first]
            draw = torch.rand((2, len(initial)), device=self.device)
            idle_only = draw[0] < self.cfg.idle_episode_fraction
            long_wait = draw[0] < self.cfg.idle_episode_fraction + self.cfg.long_wait_fraction
            countdown = torch.where(
                long_wait, 0.60 + (self.cfg.max_idle_s - 0.60) * draw[1], 0.25 + 0.35 * draw[1],
            )
            self.time_left[initial] = torch.where(idle_only, torch.inf, countdown)
            self.trigger(env_ids[~first & (self.seed_turn[env_ids] == 0.)])

    def trigger(self, env_ids):
        ids = env_ids[self.phase[env_ids] == IDLE]
        self.start_step[ids] = self._env.episode_length_buf[ids]
        self.phase[ids] = PUSH
        robot = self._env.scene['robot'].data
        self.previous_angle[ids] = self.flip_angle(robot.projected_gravity_b[ids])
        for state in (
            self.rotation, self.flight_time, self.useful_flight_time, self.stable_time,
            self.launch_speed, self.launch_root_speed, self.push_peak_vz, self.push_depth,
            self.launch_spin, self.landing_turn, self.ever_supported, self.failed, self.completed,
        ):
            state[ids] = 0
        self.standing_attempt[ids] = True

    def _update_command(self, env_ids=None):
        super()._update_command(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.phase[ids] = torch.where(self.start_step[ids] < 0, IDLE, self.phase[ids])
        self._command[ids, 2] = (self.phase[ids] == FLIGHT).float()
        self._command[ids, 3] = (self.phase[ids] == LAND).float()
        self._command[ids, 4] = self.rotation[ids].clamp(-math.pi, FULL_TURN) / FULL_TURN
        self._command[ids, 4] *= self._command[ids, 0]

    def sample(self, legs, wheels):
        """Advance once for the physics sample shared by all manager terms."""
        env = self._env
        if self._sample_step == env.common_step_counter:
            return self._terms

        self._sample_step = env.common_step_counter
        dt = env.step_dt
        robot = env.scene['robot'].data
        gravity = robot.projected_gravity_b
        angular = robot.root_link_ang_vel_b
        velocity = robot.root_link_lin_vel_w
        height = robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        age = (env.episode_length_buf - self.start_step) * dt
        push = self.phase == PUSH
        flight = (self.phase == FLIGHT) & ~self.failed
        wheel_data = env.scene['wheel_ground_contact'].data
        support = (wheel_data.found > 0).reshape(env.num_envs, 4, -1).any(2)
        wheel_impact = wheel_data.force_history.norm(dim=-1).flatten(1).amax(1) > 1.
        grounded = support.any(1) | wheel_impact
        body_data = env.scene['nonwheel_ground_touch'].data
        body_hit = (body_data.found > 0).flatten(1).any(1)
        impact = body_data.force_history.norm(dim=-1).flatten(1).amax(1) > 1.
        body_hit = body_hit | impact
        self.ever_supported |= push & grounded

        # A leg extension or tuck can move the base relative to the robot's
        # center of mass. Only whole-body vertical momentum drives flight.
        vz = (body_mass_fractions(robot) * robot.body_com_lin_vel_w[:, :, 2]).sum(1)
        torch.maximum(self.push_peak_vz, torch.where(push, vz, 0.), out=self.push_peak_vz)
        torch.maximum(
            self.push_depth, torch.where(push & grounded, STAND_BASE_HEIGHT - height, 0.),
            out=self.push_depth,
        )
        axis = self.cfg.rotation_axis
        perpendicular_axis = 1 - axis
        spin = self.directed_spin(angular)
        departure = push & self.ever_supported & ~grounded
        launch = departure & ~body_hit & (vz > 0.35)
        self.phase.copy_(torch.where(launch, FLIGHT, self.phase))
        self.launch_speed.copy_(torch.where(launch, vz, self.launch_speed))
        self.launch_root_speed.copy_(torch.where(launch, velocity[:, 2], self.launch_root_speed))
        self.launch_spin.copy_(torch.where(launch, spin, self.launch_spin))

        angle = self.flip_angle(gravity)
        delta = angle - self.previous_angle
        delta = torch.atan2(delta.sin(), delta.cos())
        trackable = (gravity[:, [perpendicular_axis, 2]].square().sum(1) > 0.5) & (delta.abs() < 0.8)
        touchdown = flight & (grounded | body_hit)
        # Include the last interval leading into contact, then freeze the turn.
        step = torch.where(flight & trackable, delta, 0.)
        previous_progress = self.rotation.clamp(0., FULL_TURN)
        self.rotation += step
        current_progress = self.rotation.clamp(0., FULL_TURN)
        progress = (current_progress - previous_progress) / FULL_TURN
        late_progress = (
            (current_progress - math.pi).clamp_min(0.)
            - (previous_progress - math.pi).clamp_min(0.)
        ) / math.pi
        self.previous_angle.copy_(angle)
        self.flight_time += flight * dt

        near_full = (self.rotation - FULL_TURN).abs() < 0.65
        valid_landing = touchdown & grounded & ~body_hit & near_full & (gravity[:, 2] < -0.80)
        minimum_flight = torch.where(self.seed_turn > 0., 0.02, 0.16)
        valid_landing &= self.flight_time >= minimum_flight
        self.landing_turn.copy_(torch.where(touchdown, self.rotation, self.landing_turn))
        self.phase.copy_(torch.where(valid_landing, LAND, self.phase))

        active = self.phase != IDLE
        land = self.phase == LAND
        wheel_speed = robot.joint_vel[:, wheels.joint_ids].square().mean(1)
        leg_error = (robot.joint_pos[:, legs.joint_ids] - robot.default_joint_pos[:, legs.joint_ids])
        pose_error = leg_error.square().mean(1)
        standing = (
            (gravity[:, 2] < -0.94) & support.all(1) & ~body_hit
            & ((height - STAND_BASE_HEIGHT).abs() < 0.08) & (pose_error < 0.16**2)
            & (velocity.norm(dim=1) < 0.30) & (angular.norm(dim=1) < 0.75)
            & (wheel_speed < 2.**2)
        )
        self.stable_time.copy_(torch.where(land & standing, self.stable_time + dt, 0.))
        success = land & ~self.completed & (self.stable_time >= 0.2 - 1e-6)
        self.completed |= success
        idle_crash = (self.phase == IDLE) & (age > 0.15) & body_hit
        self.failed |= idle_crash | (active & (
            body_hit | (departure & ~launch) | (touchdown & ~valid_landing)
            | (push & ~launch & (age >= PUSH_TIMEOUT_S))
            | (flight & ~touchdown & (self.flight_time >= FLIGHT_TIMEOUT_S))
            | (~self.completed & (age >= ATTEMPT_TIMEOUT_S - 1e-6))
        ))

        upright = (-gravity[:, 2]).clamp(0., 1.)
        stand_window = (self.phase == IDLE) | land
        stand_quality = upright * torch.exp(-((height - STAND_BASE_HEIGHT) / 0.1).square())
        rising = (vz / 2.8).clamp(0., 1.)
        directed_spin = (spin / REFERENCE_ROLL_RATE).clamp(0., 1.)
        # Give ground starts a dense vertical objective before demanding spin.
        # In play and on assisted starts, evaluate the full flip immediately.
        ramp = min(max((env.common_step_counter - 6000) / 18000, 0.), 1.)
        if not self.cfg.automatic or self.cfg.full_flip_from_start:
            ramp = 1.
        flip_weight = torch.where(self.seed_turn > 0., 1., ramp)
        jump_weight = 1. - flip_weight
        preload = push & (age < PRELOAD_S)
        drive = push & ~preload
        target_height = STAND_BASE_HEIGHT - 0.075 * (age / PRELOAD_S).clamp(0., 1.)
        preload_quality = torch.exp(-((height - target_height) / 0.045).square())
        preload_quality *= upright * support.float().mean(1)
        forward_roll_rate = step / dt
        useful_airborne = flight & ~touchdown & ~self.failed & (previous_progress < FULL_TURN - 0.15)
        useful_airtime = useful_airborne * ((forward_roll_rate - 2.) / 6.).clamp(0., 1.)
        self.useful_flight_time += (useful_airtime > 0.) * dt
        # Shift from vertical takeoff to a balanced launch. The harmonic mean
        # gives little credit to a large value on only one axis.
        target_vz = 1.2 + (COM_TAKEOFF_TARGET_M_S - 1.2) * flip_weight
        target_spin = 6. + (ROLL_TAKEOFF_TARGET_RAD_S - 6.) * flip_weight
        lift_fraction = (vz / target_vz).clamp(0., 1.)
        roll_fraction = (spin / target_spin).clamp(0., 1.)
        balanced_launch = 2. * lift_fraction * roll_fraction / (lift_fraction + roll_fraction + 1e-6)
        launch_quality = jump_weight * lift_fraction + flip_weight * balanced_launch
        turn_gap = (self.rotation - FULL_TURN).abs()
        touchdown_score = (1. - turn_gap / (0.5 * math.pi)).clamp_min(0.) * upright
        wheel_first = touchdown & grounded & ~body_hit
        idle = self.phase == IDLE
        idle_motion = (
            velocity.square().sum(1) / 0.15**2
            + angular.square().sum(1) / 0.45**2
            + 0.08 * robot.joint_vel[:, legs.joint_ids].square().mean(1)
            + 0.10 * wheel_speed
        )
        native = self.seed_turn == 0.
        self._terms = {
            'push': push * upright * rising * (0.45 + 0.55 * directed_spin),
            'preload': preload * jump_weight * preload_quality,
            'jump_drive': drive * upright * jump_weight * (vz / 1.2).clamp(0., 1.),
            'jump_takeoff': launch * jump_weight * (vz / 1.5).clamp(0., 1.) / dt,
            'launch': launch * rising * (0.35 + 0.65 * directed_spin) / dt,
            'coupled_drive': drive * upright * flip_weight * balanced_launch,
            'launch_quality': launch * launch_quality / dt,
            'launch_lift': launch * rising.square() * (0.25 + 0.75 * directed_spin) / dt,
            'progress': progress / dt,
            'useful_airtime': useful_airtime,
            'late_progress': late_progress / dt,
            'reverse': (-step).clamp_min(0.) / (FULL_TURN * dt),
            'off_axis': active * (gravity[:, axis].square() + 0.02 * angular[:, [perpendicular_axis, 2]].square().sum(1)),
            'drift': active * velocity[:, axis].square().clamp_max(4.),
            'landing': valid_landing / dt,
            'touchdown': touchdown,
            'touchdown_quality': wheel_first * touchdown_score / dt,
            'idle_pose': idle * pose_error,
            'idle_action': idle * env.action_manager.action.square().mean(1),
            'idle_motion': idle * torch.log1p(idle_motion),
            'idle_tilt': idle * (1. - upright),
            'stand': stand_window * stand_quality * support.float().mean(1),
            'settle': stand_window * (pose_error + 0.15 * velocity.square().sum(1)
                                      + 0.025 * angular.square().sum(1) + 0.012 * wheel_speed),
            'success': success / dt,
            'failure': self.failed * (1. - jump_weight * wheel_first * upright) / dt,
            'failed': self.failed,
            'completed': self.completed,
            'assisted_reset': (~native).float(),
            'standing_attempt': self.standing_attempt.float(),
            'standing_launch': (native & (self.launch_speed > 0.)).float(),
            'standing_launch_target': (
                native & (self.launch_speed >= COM_TAKEOFF_TARGET_M_S)
                & (self.launch_spin >= ROLL_TAKEOFF_TARGET_RAD_S)
            ).float(),
            'standing_landing': (native & land).float(),
            'standing_wheel_first': (native & wheel_first).float(),
            'standing_body_contact_at_touchdown': (native & touchdown & body_hit).float(),
            'standing_success': (native & self.completed & ~self.failed).float(),
            'assisted_success': (~native & self.completed & ~self.failed).float(),
            'launch_speed_m_s': self.launch_speed,
            'push_peak_com_vz_m_s': self.push_peak_vz,
            'push_crouch_depth_m': self.push_depth,
            'push_timeout': (push & ~launch & (age >= PUSH_TIMEOUT_S)).float(),
            'launch_root_speed_m_s': self.launch_root_speed,
            'launch_roll_rate_rad_s': self.launch_spin,
            'flight_time_s': self.flight_time,
            'useful_flight_time_s': self.useful_flight_time,
            'landing_turn_rad': self.landing_turn,
            'idle_pose_error_rad': idle * pose_error.sqrt(),
            'idle_tilt_deg': idle * torch.rad2deg((-gravity[:, 2]).clamp(-1., 1.).acos()),
        }
        return self._terms


@dataclass(kw_only=True)
class SideFlipCommandCfg(GreetingCommandCfg):
    rotation_axis: int = 0
    rotation_direction: int = 1
    full_flip_from_start: bool = False
    assisted_fraction: float = 0.25
    assisted_floor_fraction: float = 0.15
    assisted_ramp_steps: int = 36_000
    idle_episode_fraction: float = 0.15
    long_wait_fraction: float = 0.15
    max_idle_s: float = 2.5

    def build(self, env):
        if (self.rotation_axis, self.rotation_direction) not in ((0, 1), (1, -1)):
            raise ValueError('Expected positive roll or nose-up pitch.')
        if (
            not 0. <= self.assisted_fraction <= 1.
            or not 0. <= self.assisted_floor_fraction <= 1.
            or self.assisted_ramp_steps < 1
        ):
            raise ValueError('Side flip assistance requires fractions in [0, 1] and a positive ramp.')
        if (
            min(self.idle_episode_fraction, self.long_wait_fraction) < 0.
            or self.idle_episode_fraction + self.long_wait_fraction > 1.
            or self.max_idle_s < 0.60
        ):
            raise ValueError('Idle and long-wait fractions must fit in [0, 1], with max idle at least 0.60 s.')
        return SideFlipCommand(self, env)


def reset_side_flip(env, env_ids):
    """Sample a ballistic roll seed, with a growing share of standing starts."""
    term = env.command_manager.get_term('side_roll')
    entity = env.scene['robot']
    state = entity.data.default_root_state[env_ids].clone()
    state[:, :3] += env.scene.env_origins[env_ids]
    term.seed_turn[env_ids] = 0.
    if term.cfg.automatic and term.cfg.assisted_fraction > 0.:
        ramp = min(env.common_step_counter / term.cfg.assisted_ramp_steps, 1.)
        sample = torch.rand((5, len(env_ids)), device=env.device)
        floor = min(term.cfg.assisted_floor_fraction, term.cfg.assisted_fraction)
        assisted_probability = (1. - ramp) * term.cfg.assisted_fraction + ramp * floor
        use_seed = sample[0] < assisted_probability
        ids = env_ids[use_seed]
        fraction = 0.70 - 0.60 * ramp + sample[1, use_seed] * (0.20 + 0.50 * ramp)
        time = fraction * REFERENCE_FLIGHT_S
        turn = fraction * FULL_TURN
        rise_speed = 0.5 * 9.81 * REFERENCE_FLIGHT_S
        height = state[use_seed, 2] + time * (rise_speed - 0.5 * 9.81 * time)
        vz = rise_speed - 9.81 * time
        spin = torch.full_like(turn, REFERENCE_ROLL_RATE)

        # Gentle near-touchdown seeds bootstrap braking before the full-speed
        # ballistic states dominate. Both kinds still have to touch down.
        gentle = sample[2, use_seed] < 0.65 * (1. - ramp)
        remaining_turn = 0.22 + 0.36 * sample[1, use_seed]
        remaining_time = remaining_turn / 3.
        gentle_height = (env.scene.env_origins[ids, 2] + STAND_BASE_HEIGHT + 0.04
                         + remaining_time * (0.55 + 0.5 * 9.81 * remaining_time))
        turn = torch.where(gentle, FULL_TURN - remaining_turn, turn)
        height = torch.where(gentle, gentle_height, height)
        vz = torch.where(gentle, -0.55, vz)
        spin = torch.where(gentle, 3., spin)

        # Late-flight starts supply repetitions where wheel placement matters.
        # Back-propagate a ballistic descent from a nominal upright touchdown.
        late = sample[3, use_seed] < 0.65
        late_turn = torch.deg2rad(250. + 60. * sample[1, use_seed])
        late_spin = 8. + 4. * sample[4, use_seed]
        late_time = (FULL_TURN - late_turn) / late_spin
        late_vz = -0.55 - 0.45 * sample[4, use_seed]
        late_height = (
            env.scene.env_origins[ids, 2] + STAND_BASE_HEIGHT + 0.045
            - late_vz * late_time + 0.5 * 9.81 * late_time.square()
        )
        turn = torch.where(late, late_turn, turn)
        height = torch.where(late, late_height, height)
        vz = torch.where(late, late_vz, vz)
        spin = torch.where(late, late_spin, spin)

        term.seed_turn[ids] = turn
        state[use_seed, 2] = height
        state[use_seed, 3] = (0.5 * turn).cos()
        state[use_seed, 4:10] = 0.
        axis = term.cfg.rotation_axis
        direction = term.cfg.rotation_direction
        state[use_seed, 4 + axis] = direction * (0.5 * turn).sin()
        state[use_seed, 9] = vz
        state[use_seed, 10:13] = 0.
        state[use_seed, 10 + axis] = direction * spin
    entity.write_root_state_to_sim(state, env_ids=env_ids)


def flip_term(env, name, legs, wheels):
    return env.command_manager.get_term('side_roll').sample(legs, wheels)[name]


def collision_clearance(env, asset_cfg):
    """Conservative height of each collision geom's oriented bounding box."""
    robot = env.scene[asset_cfg.name].data
    ids = robot.indexing.geom_ids[asset_cfg.geom_ids]
    key = '_side_flip_' + asset_cfg.geom_names[0]
    bounds = getattr(env, key, None)
    if bounds is None:
        bounds = torch.as_tensor(env.sim.mj_model.geom_aabb, device=env.device, dtype=torch.float32)
        bounds = bounds.reshape(-1, 2, 3)[ids]
        setattr(env, key, bounds)
    position = robot.data.geom_xpos[:, ids, 2]
    axis = robot.data.geom_xmat[:, ids].reshape(env.num_envs, len(ids), 3, 3)[:, :, 2]
    bottom = position + (axis * bounds[:, 0]).sum(-1) - (axis.abs() * bounds[:, 1]).sum(-1)
    return bottom.amin(1) - env.scene.env_origins[:, 2]


def midair_clearance_reward(env, body_geoms):
    term = env.command_manager.get_term('side_roll')
    midair = (term.phase == FLIGHT) & ~term.failed & ~term._terms['touchdown']
    roll = term.rotation
    middle = (roll >= math.pi) & (roll < math.radians(300.))
    clearance = (collision_clearance(env, body_geoms) / 0.10).clamp(0., 1.)
    spin = (term.directed_spin(env.scene['robot'].data.root_link_ang_vel_b) / 8.).clamp(0., 1.)
    return midair * middle * clearance * spin


def midair_compact_roll_reward(env):
    term = env.command_manager.get_term('side_roll')
    robot = env.scene['robot'].data
    ids = robot.indexing.body_ids
    mass = robot.model.body_mass[:, ids, None]
    position = robot.body_com_pos_w
    center = (mass * position).sum(1, keepdim=True) / mass.sum(1, keepdim=True)
    lever = position - center
    axis = torch.zeros_like(center[:, 0])
    axis[:, 0] = 1.
    axis = quat_apply(robot.root_link_quat_w, axis)[:, None, :].expand_as(lever)
    axis_local = quat_apply_inverse(robot.body_com_quat_w, axis)
    local_inertia = (robot.model.body_inertia[:, ids] * axis_local.square()).sum(-1)
    lateral_radius_sq = torch.cross(lever, axis, dim=-1).square().sum(-1)
    roll_inertia = (local_inertia + mass.squeeze(-1) * lateral_radius_sq).sum(1)
    compactness = ((1.5 - roll_inertia) / 0.5).clamp(0., 1.)
    spin = (robot.root_link_ang_vel_b[:, 0] / 12.).clamp(0., 1.)
    roll = term.rotation
    midair = (term.phase == FLIGHT) & ~term.failed & ~term._terms['touchdown']
    window = (roll >= math.radians(220.)) & (roll < math.radians(300.))
    return midair * window * compactness * spin


def landing_preparation_reward(env, body_geoms, wheel_geoms):
    term = env.command_manager.get_term('side_roll')
    midair = (term.phase == FLIGHT) & ~term.failed & ~term._terms['touchdown']
    readiness = (1. - (term.rotation - FULL_TURN).abs() / math.radians(35.)).clamp(0., 1.)
    gravity = env.scene['robot'].data.projected_gravity_b
    wheel_height = collision_clearance(env, wheel_geoms)
    body_height = collision_clearance(env, body_geoms)
    wheel_lead = ((body_height - wheel_height) / 0.08).clamp(0., 1.)
    near_ground = (1. - wheel_height.clamp_min(0.) / 0.25).clamp(0., 1.)
    return midair * readiness * (-gravity[:, 2]).clamp(0., 1.) * wheel_lead * near_ground


def outside_practice_area(env):
    xy = env.scene['robot'].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    return xy.abs().amax(1) > 2.5


def dog27_side_flip_env_cfg(play=False, *, boosted=False):
    cfg = dog27_flat_blind_env_cfg(play=play)
    cfg.episode_length_s = 3600. if play else 7.
    cfg.curriculum = {}
    # Keep the command key used by the one-shot browser viewer.
    cfg.commands = {'side_roll': SideFlipCommandCfg(
        automatic=not play, resampling_time_range=(8., 8.),
    )}
    cfg.events['reset_base'].func = reset_side_flip
    cfg.events['reset_base'].params = {}
    cfg.events.pop('push_robot', None)
    cfg.actions['joint_pos'] = SideFlipPositionActionCfg(
        entity_name='robot', actuator_names=DOG27_LEG_JOINT_NAMES, preserve_order=True,
        scale=1.20, settle_s=0.,
    )
    hip_calf, thigh, _ = cfg.scene.entities['robot'].articulation.actuators
    hip_calf.effort_limit = hip_calf.saturation_effort = 33.
    if boosted:
        thigh.effort_limit *= 1.30
        thigh.saturation_effort *= 1.30
    del cfg.actions['wheel_vel']  # Wheel velocity targets stay at zero.
    for sensor in cfg.scene.sensors:
        if sensor.name in ('wheel_ground_contact', 'nonwheel_ground_touch'):
            sensor.history_length = cfg.decimation
        if sensor.name == 'nonwheel_ground_touch':
            sensor.primary.pattern = 'base_link|.*_(hip|thigh|calf)'

    for group in cfg.observations.values():
        group.terms.pop('command')
        group.terms.pop('phase')
        group.terms['side_roll'] = ObservationTermCfg(
            func=mdp.generated_commands, params={'command_name': 'side_roll'},
        )
    cfg.observations['critic'].terms['flight_state'] = ObservationTermCfg(func=flight_critic_obs)
    geometry = {
        'legs': SceneEntityCfg('robot', joint_names=DOG27_LEG_JOINT_NAMES),
        'wheels': SceneEntityCfg('robot', joint_names=DOG27_WHEEL_JOINT_NAMES),
    }
    cfg.terminations = {
        'time_out': TerminationTermCfg(func=mdp.time_out, time_out=True),
        'flip_failed': TerminationTermCfg(func=flip_term, params={'name': 'failed', **geometry}),
        'left_area': TerminationTermCfg(func=outside_practice_area),
    }
    if not play:
        cfg.terminations['flip_completed'] = TerminationTermCfg(
            func=flip_term, params={'name': 'completed', **geometry},
        )
    inherited = cfg.rewards
    cfg.rewards = {
        name: RewardTermCfg(func=flip_term, weight=weight, params={'name': name, **geometry})
        for name, weight in {
            'push': 5., 'preload': 6., 'jump_drive': 12., 'jump_takeoff': 4.,
            'launch': 2.5, 'coupled_drive': 4., 'launch_quality': 4., 'launch_lift': 3.,
            'progress': 8., 'useful_airtime': 3.,
            'late_progress': 4., 'reverse': -2.,
            'off_axis': -1.2, 'drift': -0.6, 'landing': 4.,
            'touchdown_quality': 3., 'idle_pose': -75., 'idle_action': -2.,
            'idle_motion': -0.8, 'idle_tilt': -6.,
            'stand': 1.5, 'settle': -3., 'success': 8., 'failure': -2.,
        }.items()
    }
    cfg.rewards.update({name: inherited[name] for name in ('action_rate_l2', 'joint_pos_limits')})
    body_geoms = SceneEntityCfg('robot', geom_names=(r'(base_link|.*_(hip|thigh|calf))(_[0-9]+)?_collision',))
    wheel_geoms = SceneEntityCfg('robot', geom_names=(r'.*_wheel_collision',))
    cfg.rewards['midair_clearance'] = RewardTermCfg(
        func=midair_clearance_reward, weight=6., params={'body_geoms': body_geoms},
    )
    cfg.rewards['midair_compact_roll'] = RewardTermCfg(func=midair_compact_roll_reward, weight=16.)
    cfg.rewards['landing_preparation'] = RewardTermCfg(
        func=landing_preparation_reward, weight=8.,
        params={'body_geoms': body_geoms, 'wheel_geoms': wheel_geoms},
    )
    cfg.metrics = {
        name: MetricsTermCfg(func=flip_term, params={'name': name, **geometry}, reduce='last')
        for name in (
            'assisted_reset', 'standing_attempt', 'standing_launch', 'standing_launch_target',
            'standing_landing', 'standing_success',
            'assisted_success', 'launch_speed_m_s', 'launch_root_speed_m_s', 'launch_roll_rate_rad_s',
            'flight_time_s', 'useful_flight_time_s', 'landing_turn_rad',
            'push_peak_com_vz_m_s', 'push_crouch_depth_m', 'push_timeout',
        )
    }
    for name in (
        'standing_wheel_first', 'idle_pose_error_rad', 'idle_tilt_deg',
    ):
        cfg.metrics[name] = MetricsTermCfg(
            func=flip_term, params={'name': name, **geometry}, reduce='max',
        )
    return cfg


def dog27_side_flip_runner_cfg(*, boosted=False):
    cfg = dog27_blind_ppo_runner_cfg()
    cfg.experiment_name = 'dog27_side_flip_v11_boosted' if boosted else 'dog27_side_flip_33nm'
    cfg.actor.distribution_cfg['init_std'] = 0.30
    cfg.algorithm.gamma = 0.995
    cfg.clip_actions = 1.
    return cfg


def idle_action_jump(env):
    term = env.command_manager.get_term('side_roll')
    change = env.action_manager.action - env.action_manager.prev_action
    return (term.phase == IDLE) * change.abs().amax(1)


def idle_action_spike_cost(env):
    return (idle_action_jump(env) - 0.10).clamp_min(0.).square()


def dog27_side_flip_idle_env_cfg(play=False):
    cfg = dog27_side_flip_env_cfg(play=play)
    if not play:
        cfg.episode_length_s = 20.
        # Longer idle episodes consume more samples even at lower frequency.
        cfg.commands['side_roll'].idle_episode_fraction = 0.06
    cfg.rewards['idle_action_spike'] = RewardTermCfg(func=idle_action_spike_cost, weight=-4.)
    cfg.metrics['idle_action_jump'] = MetricsTermCfg(func=idle_action_jump, reduce='max')
    return cfg


def dog27_side_flip_idle_runner_cfg():
    cfg = dog27_side_flip_runner_cfg()
    cfg.experiment_name = 'dog27_side_flip_33nm_idle'
    return cfg


def heading_angle(quaternion):
    w, x, y, z = quaternion.unbind(-1)
    return torch.atan2(2. * (x * y + w * z), 1. - 2. * (y.square() + z.square()))


class SideFlipHeadingCommand(SideFlipCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.start_xy = self.age.new_zeros((self.num_envs, 2))
        self.start_heading = torch.zeros_like(self.age)

    def trigger(self, env_ids):
        ids = env_ids[self.phase[env_ids] == IDLE]
        robot = self._env.scene['robot'].data
        self.start_xy[ids] = robot.root_link_pos_w[ids, :2]
        self.start_heading[ids] = heading_angle(robot.root_link_quat_w[ids])
        super().trigger(env_ids)

    def sample(self, legs, wheels):
        new_step = self._sample_step != self._env.common_step_counter
        terms = super().sample(legs, wheels)
        if not new_step:
            return terms
        robot = self._env.scene['robot'].data
        raw_heading = heading_angle(robot.root_link_quat_w) - self.start_heading
        yaw_error = torch.atan2(raw_heading.sin(), raw_heading.cos()).abs()
        ground_attempt = self.standing_attempt & (self.seed_turn == 0.)
        maneuver = (self.phase == PUSH) | (self.phase == FLIGHT)
        early_flip = (self.phase == PUSH) | ((self.phase == FLIGHT) & (self.rotation < math.pi))
        recovering = self.phase == LAND
        planar_error = (robot.root_link_pos_w[:, :2] - self.start_xy).norm(dim=1)
        first_wheel_landing = terms['landing'] > 0.
        settled = terms['success'] > 0.
        # Require clean landing as before. Prefer less drift at that landing
        # while allowing lateral travel during the push-off and flight.
        terms.update(
            heading_drift=ground_attempt * (maneuver | recovering) * (1. - yaw_error.cos()),
            early_heading_drift=ground_attempt * early_flip * (1. - yaw_error.cos()),
            early_heading_peak_deg=ground_attempt * early_flip * torch.rad2deg(yaw_error),
            landing_offset=ground_attempt * first_wheel_landing * (planar_error / 0.3).clamp_max(2.) / self._env.step_dt,
            settled_heading_deg=ground_attempt * settled * torch.rad2deg(yaw_error),
            settled_offset_m=ground_attempt * settled * planar_error,
            aligned_success=ground_attempt * terms['success'] * torch.exp(
                -(yaw_error / math.radians(35.)).square()
            ),
        )
        return terms


@dataclass(kw_only=True)
class SideFlipHeadingCommandCfg(SideFlipCommandCfg):
    def build(self, env):
        return SideFlipHeadingCommand(self, env)


def _add_side_flip_heading_terms(cfg):
    cfg.commands['side_roll'] = SideFlipHeadingCommandCfg(**vars(cfg.commands['side_roll']))
    geometry = cfg.rewards['stand'].params
    for name, weight in (('heading_drift', -6.), ('landing_offset', -0.6)):
        cfg.rewards[name] = RewardTermCfg(func=flip_term, weight=weight, params={**geometry, 'name': name})
    for name in ('settled_heading_deg', 'settled_offset_m'):
        cfg.metrics[name] = MetricsTermCfg(func=flip_term, params={**geometry, 'name': name}, reduce='max')
    return cfg


def dog27_side_flip_heading_env_cfg(play=False):
    return _add_side_flip_heading_terms(dog27_side_flip_idle_env_cfg(play=play))


def dog27_side_flip_stable_env_cfg(play=False):
    cfg = dog27_side_flip_env_cfg(play=play)
    command = cfg.commands['side_roll']
    command.full_flip_from_start = True
    command.assisted_fraction = 0.
    command.assisted_floor_fraction = 0.
    _add_side_flip_heading_terms(cfg)
    cfg.rewards['touchdown_quality'].weight = 4.
    cfg.rewards['success'].weight = 12.
    return cfg


def dog27_side_flip_stable_runner_cfg():
    cfg = dog27_side_flip_runner_cfg()
    cfg.experiment_name = 'dog27_side_flip_33nm_stable'
    cfg.algorithm.learning_rate = 1e-4
    cfg.algorithm.schedule = 'fixed'
    cfg.algorithm.entropy_coef = 0.001
    return cfg


def dog27_side_flip_early_heading_env_cfg(play=False):
    cfg = dog27_side_flip_stable_env_cfg(play=play)
    geometry = cfg.rewards['stand'].params
    cfg.rewards['early_heading_drift'] = RewardTermCfg(
        func=flip_term, weight=-12., params={**geometry, 'name': 'early_heading_drift'},
    )
    cfg.metrics['early_heading_peak_deg'] = MetricsTermCfg(
        func=flip_term, params={**geometry, 'name': 'early_heading_peak_deg'}, reduce='max',
    )
    return cfg


def dog27_side_flip_early_heading_runner_cfg():
    cfg = dog27_side_flip_stable_runner_cfg()
    cfg.experiment_name = 'dog27_side_flip_33nm_early_heading'
    return cfg


def dog27_side_flip_aligned_env_cfg(play=False):
    cfg = dog27_side_flip_early_heading_env_cfg(play=play)
    cfg.rewards['early_heading_drift'].weight = -16.
    cfg.rewards['aligned_success'] = RewardTermCfg(
        func=flip_term, weight=5., params={**cfg.rewards['success'].params, 'name': 'aligned_success'},
    )
    return cfg


def dog27_side_flip_aligned_runner_cfg():
    cfg = dog27_side_flip_early_heading_runner_cfg()
    cfg.experiment_name = 'dog27_side_flip_33nm_aligned'
    cfg.algorithm.learning_rate = 5e-5
    return cfg


def dog27_side_flip_heading_runner_cfg():
    cfg = dog27_side_flip_idle_runner_cfg()
    cfg.experiment_name = 'dog27_side_flip_33nm_heading'
    return cfg


@dataclass(kw_only=True)
class SideFlipBalancedCommandCfg(SideFlipHeadingCommandCfg):
    idle_teacher_checkpoint: str = (
        'logs/rsl_rl/dog27_side_flip_33nm_idle/2026-12-07_20-01-25/model_299.pt'
    )


def idle_reference_error(env):
    term = env.command_manager.get_term('side_roll')
    with torch.no_grad():
        reference = env.side_flip_idle_teacher(env.obs_buf).clamp(-1., 1.)
    error = env.action_manager.action - reference
    return (term.phase == IDLE) * error.square().mean(1)


def dog27_side_flip_balanced_env_cfg(play=False):
    cfg = dog27_side_flip_heading_env_cfg(play=play)
    cfg.commands['side_roll'] = SideFlipBalancedCommandCfg(**vars(cfg.commands['side_roll']))
    if not play:
        cfg.rewards['idle_reference'] = RewardTermCfg(func=idle_reference_error, weight=-12.)
    return cfg


def dog27_side_flip_balanced_runner_cfg():
    cfg = dog27_side_flip_heading_runner_cfg()
    cfg.experiment_name = 'dog27_side_flip_33nm_balanced'
    cfg.algorithm.learning_rate = 1e-4
    cfg.algorithm.schedule = 'fixed'
    cfg.algorithm.entropy_coef = 0.001
    return cfg


def dog27_side_flip_aligned_idle_env_cfg(play=False):
    cfg = dog27_side_flip_aligned_env_cfg(play=play)
    if not play:
        cfg.episode_length_s = 27.
        cfg.commands['side_roll'].idle_episode_fraction = 0.06
    cfg.rewards['idle_pose'].weight = -95.
    cfg.rewards['idle_motion'].weight = -2.
    cfg.rewards['idle_action_spike'] = RewardTermCfg(func=idle_action_spike_cost, weight=-8.)
    cfg.metrics['idle_action_jump'] = MetricsTermCfg(func=idle_action_jump, reduce='max')
    return cfg


def dog27_side_flip_aligned_idle_runner_cfg():
    cfg = dog27_side_flip_aligned_runner_cfg()
    cfg.experiment_name = 'dog27_side_flip_33nm_aligned_idle'
    return cfg


def idle_default_target_cost(env):
    action = env.action_manager.get_term('joint_pos')
    robot = env.scene['robot'].data
    error = action.target_position - robot.default_joint_pos[:, action.target_ids]
    squared_error = (error / 0.10).square()
    idle = env.command_manager.get_term('side_roll').phase == IDLE
    return idle * (squared_error.mean(1) + squared_error.amax(1))


def idle_target_spike_cost(env):
    action = env.action_manager.get_term('joint_pos')
    target_step = action.target_velocity.abs().amax(1) * env.step_dt
    idle = env.command_manager.get_term('side_roll').phase == IDLE
    return idle * (target_step / 0.035 - 1.).clamp_min(0.).square()


def dog27_side_flip_default_idle_env_cfg(play=False):
    cfg = dog27_side_flip_aligned_idle_env_cfg(play=play)
    cfg.rewards['idle_default_target'] = RewardTermCfg(func=idle_default_target_cost, weight=-3.)
    cfg.rewards['idle_action_spike'] = RewardTermCfg(func=idle_target_spike_cost, weight=-3.)
    return cfg


def dog27_side_flip_default_idle_runner_cfg():
    cfg = dog27_side_flip_aligned_idle_runner_cfg()
    cfg.experiment_name = 'dog27_side_flip_33nm_default_idle'
    return cfg
