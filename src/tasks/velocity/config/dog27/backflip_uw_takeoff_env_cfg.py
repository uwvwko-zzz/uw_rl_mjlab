"""Dog27 reward and phase port of uw-backflip's dog27_backflip_takeoff."""

import math
from typing import Literal

import torch
from mjlab.envs import mdp
from mjlab.managers import MetricsTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from src.assets.robots.dog27.dog27_constants import RS02_SPEED, RS03_SPEED

from .backflip_env_cfg import dog27_backflip_env_cfg, dog27_backflip_runner_cfg, flip_state

TAKEOFF_START = .50
TAKEOFF_END = .75
TAKEOFF_EVENT_END = 1.05
ROTATION_END = 1.
LANDING_START = 1.40
TARGET_HEIGHT = .477
SAFETY_START = .05
SAFETY_RAMP_STEPS = 30_000
TAKEOFF_CONFIRM_TIME = .10
TAKEOFF_CONFIRM_ANGLE = 1.20
MIN_TOUCHDOWN_AIR_ANGLE = 4.85
LANDING_HOLD_TIME = .30
AIRBORNE_PITCH_LEAD = .8
TakeoffVariant = Literal['rear_pair', 'continue', 'from0', 'airborne']

# Source Dog27 disables the separate Go2 head rewards.
WEIGHTS = {
    'ang_vel_y': 5., 'ang_vel_z': -1., 'lin_vel_z': 20.,
    'orientation_control': -1., 'feet_height_before_backflip': -30.,
    'height_control': -10., 'default_pose': -5., 'actions_symmetry': -.1,
    'gravity_y': -10., 'feet_distance': -1., 'action_rate': -.01,
    'action_jerk': -.02, 'dof_vel_limits': -5., 'rotation_progress': 50.,
    'flip_completion': 500., 'flip_success': 500., 'recovery_upright': 5.,
    'recovery_height': 3., 'recovery_default_pose': 2., 'recovery_still': 2.,
    'recovery_feet_contact': 2., 'rear_leg_action_rate': -.03,
    'rear_leg_symmetry': -.5, 'recovery_dof_velocity': -.5,
    'undesired_body_contact': -10., 'dof_pos_limits': -5.,
    'joint_target_limits': -.5, 'landing_impact': -3., 'takeoff_impulse': 400.,
    'early_touchdown': -150.,
}


class TakeoffState:
    def __init__(self, env):
        robot = env.scene['robot']
        term = env.action_manager.get_term('joint_pos')
        names = term.target_names
        joints = ('hip', 'thigh', 'calf')
        self.right = [names.index(f'{leg}_{joint}_joint') for leg in ('FR', 'RR') for joint in joints]
        self.left = [names.index(f'{leg}_{joint}_joint') for leg in ('FL', 'RL') for joint in joints]
        self.rear = self.right[3:] + self.left[3:]
        self.leg_ids = term.target_ids
        self.wheel_ids, _ = robot.find_bodies(('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'), preserve_order=True)
        wheel_names = env.scene['wheel_ground_contact'].primary_names
        self.front_contact_ids = [wheel_names.index(name) for name in ('FL_foot', 'FR_foot')]
        self.rear_contact_ids = [wheel_names.index(name) for name in ('RL_foot', 'RR_foot')]
        self.speed_all = torch.tensor(
            [RS03_SPEED if '_thigh_' in name else RS02_SPEED for name in robot.joint_names],
            device=env.device,
        )
        self.step = -1
        # Global curriculum state survives individual environment resets.
        self.first_success_step = torch.full((), -1, dtype=torch.long, device=env.device)
        self.terms = {}
        self.angle = torch.zeros(env.num_envs, device=env.device)
        self.best = torch.zeros_like(self.angle)
        self.completed = torch.zeros_like(self.angle, dtype=torch.bool)
        self.success = torch.zeros_like(self.completed)
        self.wheel_support = torch.zeros_like(self.completed)
        self.rear_pair_phase = torch.zeros_like(self.completed)
        self.front_unloaded = torch.zeros_like(self.completed)
        self.front_recontact = torch.zeros_like(self.completed)
        self.wrong_takeoff_order = torch.zeros_like(self.completed)
        self.took_off = torch.zeros_like(self.completed)
        self.touched_down = torch.zeros_like(self.completed)
        self.early_touchdown = torch.zeros_like(self.completed)
        self.takeoff_confirmed = torch.zeros_like(self.completed)
        self.touchdown_on_wheels = torch.zeros_like(self.completed)
        self.landing_body_contact = torch.zeros_like(self.completed)
        self.air_time = torch.zeros_like(self.angle)
        self.air_angle = torch.zeros_like(self.angle)
        self.best_air_angle = torch.zeros_like(self.angle)
        self.stable_time = torch.zeros_like(self.angle)
        self.launch_quality = torch.zeros_like(self.angle)
        self.launch_vz = torch.zeros_like(self.angle)
        self.launch_spin = torch.zeros_like(self.angle)

    def clear(self, ids):
        for state in (self.angle, self.best, self.completed, self.success, self.wheel_support,
                      self.rear_pair_phase, self.front_unloaded, self.front_recontact,
                      self.wrong_takeoff_order,
                      self.took_off, self.touched_down, self.early_touchdown,
                      self.takeoff_confirmed, self.touchdown_on_wheels, self.landing_body_contact,
                      self.air_time, self.air_angle, self.best_air_angle, self.stable_time,
                      self.launch_quality, self.launch_vz, self.launch_spin):
            state[ids] = 0


def takeoff_state(env):
    if not hasattr(env, '_dog27_uw_takeoff'):
        env._dog27_uw_takeoff = TakeoffState(env)
    return env._dog27_uw_takeoff


def reset_uw_takeoff(env, env_ids, *, play):
    # Keep the source's neutral reset pose and Dog27's trigger/idle convention.
    mdp.reset_root_state_uniform(env, env_ids, pose_range={})
    command = flip_state(env)
    command.pitch14 = True
    if play:
        command.start[env_ids] = .85
    else:
        wait = torch.empty_like(command.start[env_ids]).uniform_(.70, 1.50)
        command.start[env_ids] = torch.where(torch.rand_like(wait) < .20, torch.inf, wait)
    if hasattr(env, '_dog27_uw_takeoff'):
        takeoff_state(env).clear(env_ids)


def safety_progress(env, state):
    elapsed = env.common_step_counter - state.first_success_step
    progress = (elapsed / SAFETY_RAMP_STEPS).clamp(0., 1.)
    return torch.where(state.first_success_step >= 0, progress, 0.)


def safety_scale(env, state, *, start=SAFETY_START):
    return start + (1. - start) * safety_progress(env, state)


def update_contact_order(state, commanded, front_contact, rear_pair_contact):
    before_takeoff = commanded & ~state.took_off
    needs_rear_pair = front_contact | ~state.rear_pair_phase
    state.wrong_takeoff_order |= before_takeoff & needs_rear_pair & ~rear_pair_contact
    # A front recontact starts a new transition and requires rear-only support
    # with both rear wheels again before the next departure.
    rear_phase = ~front_contact & (state.rear_pair_phase | rear_pair_contact)
    state.rear_pair_phase[:] = torch.where(before_takeoff, rear_phase, state.rear_pair_phase)


def update_uw_takeoff(env, *, variant: TakeoffVariant = 'rear_pair'):
    state = takeoff_state(env)
    if state.step == env.common_step_counter:
        return state
    state.step = env.common_step_counter
    continue_flip = variant == 'continue'
    from0 = variant == 'from0'
    airborne_lead = variant == 'airborne'
    track_first_flight = continue_flip or airborne_lead

    age = env.episode_length_buf * env.step_dt - flip_state(env).start
    commanded = age >= 0.
    robot = env.scene['robot'].data
    gravity = robot.projected_gravity_b
    angular = robot.root_link_ang_vel_b
    linear = robot.root_link_lin_vel_w
    height = robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    foot_pos = robot.body_link_pos_w[:, state.wheel_ids]
    root_quat = robot.root_link_quat_w[:, None].expand(-1, 4, -1)
    feet_b = quat_apply_inverse(root_quat, foot_pos - robot.root_link_pos_w[:, None])
    actions = env.action_manager.action
    previous = env.action_manager.prev_action
    previous2 = env.action_manager.prev_prev_action
    legs = robot.joint_pos[:, state.leg_ids]
    defaults = robot.default_joint_pos[:, state.leg_ids]
    pose_error = legs - defaults

    wheel_force = env.scene['wheel_ground_contact'].data.force.reshape(env.num_envs, 4, -1, 3)
    wheel_force = wheel_force.norm(dim=-1).amax(dim=2)
    wheel_touch = wheel_force > 5.
    front_contact = wheel_touch[:, state.front_contact_ids].any(1)
    rear_contact = wheel_touch[:, state.rear_contact_ids]
    update_contact_order(
        state, commanded & (age <= TAKEOFF_EVENT_END), front_contact, rear_contact.all(1),
    )
    preparing_launch = commanded & (age <= TAKEOFF_EVENT_END) & ~state.took_off
    state.front_unloaded |= preparing_launch & ~front_contact & rear_contact.all(1)
    state.front_recontact |= preparing_launch & state.front_unloaded & front_contact
    grounded = wheel_touch.any(1)
    body_force = env.scene['uw_nonwheel_force'].data.force.norm(dim=-1).flatten(1).amax(1)
    pitch_rate = -angular[:, 1]
    vz = linear[:, 2]
    departure = state.wheel_support & ~grounded & (body_force <= 5.) & ~state.took_off & (
        (age >= TAKEOFF_START) & (age <= TAKEOFF_EVENT_END) & (vz >= .25)
    )
    if variant == 'rear_pair':
        departure &= state.rear_pair_phase & ~state.wrong_takeoff_order
    state.wheel_support[:] = grounded
    state.took_off |= departure
    state.launch_vz[:] = torch.where(departure, vz, state.launch_vz)
    state.launch_spin[:] = torch.where(departure, pitch_rate, state.launch_spin)
    quality = ((vz - .25) / .95).clamp(0., 1.) * (pitch_rate / 12.).clamp(0., 1.)
    state.launch_quality[:] = torch.where(departure, quality, state.launch_quality)
    contact = grounded | (body_force > 5.)
    first_touch = state.took_off & ~state.touched_down & contact
    if track_first_flight:
        # Integrate the airborne interval up to contact. A vertical pitch while
        # supported on the rear wheels never contributes to the flight angle.
        flight_interval = state.took_off & ~state.touched_down & ~departure
        state.air_angle += flight_interval * pitch_rate.clamp(-20., 20.) * env.step_dt
    premature = first_touch & ((state.air_angle < MIN_TOUCHDOWN_AIR_ANGLE) | (body_force > 5.))
    state.touched_down |= first_touch
    state.touchdown_on_wheels |= first_touch & grounded & (body_force <= 5.)
    state.landing_body_contact |= state.touched_down & (body_force > 5.)
    state.early_touchdown |= premature
    clean_air = state.took_off & ~state.touched_down & ~departure
    state.air_time += clean_air * env.step_dt
    if not track_first_flight:
        state.air_angle += clean_air * pitch_rate.clamp(-20., 20.) * env.step_dt
    confirmed = clean_air & ~state.takeoff_confirmed & (
        (state.air_time >= TAKEOFF_CONFIRM_TIME - 1e-6) & (state.air_angle >= TAKEOFF_CONFIRM_ANGLE)
    )
    state.takeoff_confirmed |= confirmed
    maneuver_active = ~state.touched_down & ~state.wrong_takeoff_order
    if from0:
        # The original takeoff run kept the clock-based steering and continued
        # rewarding new pitch after an intermediate wheel contact.
        maneuver_active = commanded

    # Include the windup and first flight in total pitch. Ground motion after
    # touchdown cannot retroactively complete a short flip.
    rotating = commanded & (~state.touched_down | first_touch) if track_first_flight else commanded
    state.angle += rotating * pitch_rate.clamp(-20., 20.) * env.step_dt
    best = torch.maximum(state.best, state.angle)
    rotation_delta = best - state.best
    state.best[:] = best
    valid_attempt = commanded if from0 else state.took_off & ~state.early_touchdown
    if track_first_flight:
        best_air = torch.maximum(state.best_air_angle, state.air_angle)
        air_delta = best_air - state.best_air_angle
        rotation_delta = torch.where(state.took_off, air_delta, rotation_delta) if airborne_lead else air_delta
        state.best_air_angle[:] = best_air
        maneuver_active = ~state.touched_down
    completion = (best >= 5.50) & valid_attempt & ~state.completed
    if track_first_flight:
        completion &= state.air_angle >= MIN_TOUCHDOWN_AIR_ANGLE
    state.completed |= completion
    recovering = state.completed & valid_attempt & (age >= LANDING_START)
    if track_first_flight:
        recovering = state.completed & valid_attempt & state.touchdown_on_wheels & ~state.landing_body_contact
    stable = recovering & (best >= 5.80) & (-gravity[:, 2] >= .90) & (height >= .38) & (
        (angular[:, 1].abs() <= 2.) & (pose_error.abs().amax(1) <= .30) & (wheel_touch.sum(1) >= 3)
    )
    if track_first_flight:
        stable &= (angular.norm(dim=1) < 2.) & (linear.norm(dim=1) < .35)
        state.stable_time[:] = torch.where(stable, state.stable_time + env.step_dt, 0.)
        stable = state.stable_time >= LANDING_HOLD_TIME - 1e-6
    success = stable & ~state.success
    state.success |= success
    start_ramp = (state.first_success_step < 0) & success.any()
    state.first_success_step.copy_(torch.where(
        start_ramp, env.common_step_counter, state.first_success_step,
    ))
    safety = safety_scale(env, state, start=0. if airborne_lead else SAFETY_START)

    pitch_ref = -4. * math.pi * (age - TAKEOFF_START).clamp(0., .5)
    gravity_ref = torch.stack((pitch_ref.sin(), torch.zeros_like(age), -pitch_ref.cos()), dim=1)
    feet_height = (foot_pos[:, :, 2] - env.scene.env_origins[:, None, 2] - .097).clamp_min(0.)
    overspeed = (robot.joint_vel.abs() / (.8 * state.speed_all) - 1.).clamp(0., 4.)
    contact_excess = ((wheel_force.amax(1) - 350.) / 350.).clamp(0., 5.)
    nominal_pose = (age < TAKEOFF_START) | (age > LANDING_START)
    after_takeoff = age > TAKEOFF_START
    after_landing = age > LANDING_START
    pitch_window = (age > TAKEOFF_START) & (age < ROTATION_END)
    lift_window = (age > TAKEOFF_START) & (age < TAKEOFF_END)
    orientation_cost = (gravity - gravity_ref).square().sum(1)
    max_pitch_rate = 7.2
    if continue_flip:
        launch_window = (age >= TAKEOFF_START) & (age <= TAKEOFF_EVENT_END)
        pitch_window = (launch_window & ~state.took_off) | (state.took_off & ~state.touched_down)
        lift_window = launch_window & (~state.took_off | departure)
        after_landing = state.touched_down | ((age > TAKEOFF_EVENT_END) & ~state.took_off)
        nominal_pose = (age < TAKEOFF_START) | after_landing
        orientation_cost = (2. * (1. + gravity[:, 2])).clamp_min(0.) * nominal_pose
        max_pitch_rate = 15.
    if airborne_lead:
        # Port Dog27AirborneBackflip's lead target only after a real departure.
        # Keep the original UW reward windows and posture before launch.
        in_flight = state.took_off & ~state.touched_down
        pitch_window = torch.where(state.took_off, in_flight & ~state.completed, pitch_window)
        lift_window &= ~state.touched_down
        desired_pitch = -(state.best + AIRBORNE_PITCH_LEAD).clamp_max(2. * math.pi)
        pitch_ref = torch.where(in_flight, desired_pitch, pitch_ref)
        pitch_ref = torch.where(state.touched_down, 0., pitch_ref)
        gravity_ref = torch.stack((pitch_ref.sin(), torch.zeros_like(age), -pitch_ref.cos()), dim=1)
        orientation_cost = (gravity - gravity_ref).square().sum(1)
        nominal_pose |= state.touched_down
        after_landing |= state.touched_down
    # Match the source's 95% soft joint range and raw (pre-slew) target term.
    limits = robot.joint_pos_limits[:, state.leg_ids]
    middle = limits.mean(-1)
    half = (limits[..., 1] - limits[..., 0]) * .475
    limits_lo, limits_hi = middle - half, middle + half
    action_term = env.action_manager.get_term('joint_pos')
    raw_target = defaults + action_term.raw_action * action_term.cfg.scale
    leg_excess = (limits_lo - legs).clamp_min(0.) + (legs - limits_hi).clamp_min(0.)
    target_excess = (limits_lo - raw_target).clamp_min(0.) + (raw_target - limits_hi).clamp_min(0.)
    delta = actions - previous
    state.terms = {
        'ang_vel_y': pitch_rate.clamp(-max_pitch_rate, max_pitch_rate) * maneuver_active * pitch_window,
        'ang_vel_z': angular[:, 2].abs(),
        'lin_vel_z': vz.clamp_max(3.) * maneuver_active * lift_window,
        'orientation_control': orientation_cost,
        'feet_height_before_backflip': feet_height.sum(1) * (age < TAKEOFF_START),
        'height_control': (height - TARGET_HEIGHT).square() * ((age < .4) | after_landing),
        'default_pose': pose_error.square().sum(1) * nominal_pose,
        'actions_symmetry': (actions[:, state.right] + actions[:, state.left]).square().sum(1),
        'gravity_y': gravity[:, 1].square(),
        'feet_distance': feet_b[:, :, 1].square().sum(1),
        'action_rate': delta.square().sum(1),
        'action_jerk': safety * (delta - (previous - previous2)).square().sum(1),
        'dof_vel_limits': safety * overspeed.square().sum(1),
        'rotation_progress': rotation_delta * maneuver_active,
        'flip_completion': completion.float(),
        'flip_success': success.float(),
        'recovery_upright': torch.exp(-4. * gravity[:, :2].square().sum(1)) * recovering,
        'recovery_height': torch.exp(-((height - TARGET_HEIGHT) / .10).square()) * recovering,
        'recovery_default_pose': torch.exp(-pose_error.square().mean(1) / .09) * recovering,
        'recovery_still': torch.exp(-.5 * (angular.square().sum(1) + .25 * linear.square().sum(1))) * recovering,
        'recovery_feet_contact': wheel_touch.float().mean(1) * recovering,
        'rear_leg_action_rate': safety * delta[:, state.rear].square().sum(1) * after_takeoff,
        'rear_leg_symmetry': safety * (legs[:, state.right[3:]] + legs[:, state.left[3:]]).square().sum(1) * after_takeoff,
        'recovery_dof_velocity': safety * (robot.joint_vel.abs() / 10.).clamp_max(2.).square().sum(1) * after_landing,
        'undesired_body_contact': safety * (body_force / 100.).clamp_max(5.),
        'dof_pos_limits': safety * leg_excess.sum(1),
        'joint_target_limits': safety * target_excess.square().sum(1),
        'landing_impact': safety * contact_excess.square() * after_landing,
        'takeoff_impulse': (.35 * departure + .65 * confirmed) * state.launch_quality,
        'early_touchdown': premature.float(),
    }
    if from0:
        state.terms['takeoff_impulse'] = departure * quality
    if track_first_flight:
        state.terms['rotation_progress'] = rotation_delta
    if continue_flip:
        state.terms['body_first_touchdown'] = (first_touch & (body_force > 5.)).float()
    return state


def uw_reward(env, name, *, variant: TakeoffVariant = 'rear_pair'):
    return update_uw_takeoff(env, variant=variant).terms[name]


def uw_metric(env, name):
    return getattr(takeoff_state(env), name)


def velocity_termination(env):
    state = takeoff_state(env)
    limit = velocity_limit_ratio(env, state)
    return (env.scene['robot'].data.joint_vel.abs() / state.speed_all).amax(1) > limit


def velocity_limit_ratio(env, state):
    return 3. + (1.05 - 3.) * safety_progress(env, state)


def safety_metric(env):
    return velocity_limit_ratio(env, takeoff_state(env)).expand(env.num_envs)


def airborne_safety_scale(env):
    return safety_scale(env, takeoff_state(env), start=0.).expand(env.num_envs)


def maneuver_timeout(env):
    age = env.episode_length_buf * env.step_dt - flip_state(env).start
    return age > 3.


def dog27_uw_takeoff_env_cfg(play=False, *, variant: TakeoffVariant = 'rear_pair'):
    cfg = dog27_backflip_env_cfg(play=play, pitch14=True)
    cfg.episode_length_s = 4.5  # Room for the Dog27 trigger delay plus source 3 s rollout.
    cfg.events['reset_base'].func = reset_uw_takeoff
    cfg.events['reset_base'].params = {'play': play}
    contact = next(sensor for sensor in cfg.scene.sensors if sensor.name == 'flip_nonwheel_contact')
    contact.name = 'uw_nonwheel_force'
    contact.fields = ('found', 'force')
    contact.reduce = 'netforce'
    idle = cfg.rewards['idle_motion']
    weights = dict(WEIGHTS)
    if variant in ('from0', 'airborne'):
        del weights['early_touchdown']
    if variant == 'airborne':
        del weights['takeoff_impulse']
    if variant == 'continue':
        # Keep partial rear-to-air progress valuable during exploration and
        # apply the larger penalty to an actual body-first impact.
        weights.update(early_touchdown=-25., body_first_touchdown=-125.)
    cfg.rewards = {
        name: RewardTermCfg(func=uw_reward, weight=weight,
                            params={'name': name, 'variant': variant})
        for name, weight in weights.items()
    }
    cfg.rewards['idle_motion'] = idle
    # The Isaac task terminates on timeout or excessive joint velocity.
    cfg.terminations = {
        'time_out': cfg.terminations['time_out'],
        'joint_overspeed': TerminationTermCfg(func=velocity_termination),
    }
    if variant in ('rear_pair', 'continue'):
        cfg.terminations['maneuver_timeout'] = TerminationTermCfg(func=maneuver_timeout, time_out=True)
    cfg.metrics = {
        label: MetricsTermCfg(func=uw_metric, reduce='last', params={'name': attr})
        for label, attr in {
            'flip_angle_rad': 'best', 'flip_completed': 'completed',
            'flip_succeeded': 'success', 'takeoff_rate': 'took_off',
            'takeoff_vertical_m_s': 'launch_vz', 'takeoff_backward_rad_s': 'launch_spin',
            'takeoff_confirmed': 'takeoff_confirmed', 'early_touchdown': 'early_touchdown',
            'first_flight_time_s': 'air_time', 'first_flight_angle_rad': 'air_angle',
            'rear_pair_phase': 'rear_pair_phase', 'wrong_takeoff_order': 'wrong_takeoff_order',
        }.items()
    }
    cfg.metrics['velocity_termination_ratio'] = MetricsTermCfg(func=safety_metric, reduce='last')
    if variant == 'airborne':
        cfg.metrics['safety_curriculum_scale'] = MetricsTermCfg(func=airborne_safety_scale, reduce='last')
    if variant != 'rear_pair':
        cfg.metrics['front_recontact_before_takeoff'] = MetricsTermCfg(
            func=uw_metric, reduce='last', params={'name': 'front_recontact'},
        )
    if variant in ('continue', 'airborne'):
        cfg.metrics['wheel_first_touchdown'] = MetricsTermCfg(
            func=uw_metric, reduce='last', params={'name': 'touchdown_on_wheels'},
        )
        # Unlike the instantaneous stable-time counter, max records a landing
        # followed by a later loss of balance.
        cfg.metrics['landing_hold_s'] = MetricsTermCfg(
            func=uw_metric, reduce='max', params={'name': 'stable_time'},
        )
    return cfg


def dog27_uw_takeoff_runner_cfg(*, variant: TakeoffVariant = 'rear_pair'):
    cfg = dog27_backflip_runner_cfg()
    if variant == 'rear_pair':
        cfg.experiment_name = 'dog27_backflip_uw_takeoff'
    else:
        cfg.experiment_name = f'dog27_backflip_uw_takeoff_{variant}'
    return cfg
