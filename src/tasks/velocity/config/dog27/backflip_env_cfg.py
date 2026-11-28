"""Blind, single-command Dog27 backflip with contact-gated rewards."""
from dataclasses import dataclass, replace
import math

import torch
from mjlab.envs import mdp
from mjlab.managers import MetricsTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg

from mjlab.sensor import ContactMatch, ContactSensorCfg

from src.assets.robots.dog27.dog27_constants import get_spec
from src.tasks.velocity.mdp.terminations import illegal_contact

from .recovery_env_cfg import (
    RecoveryPositionAction, RecoveryPositionActionCfg, dog27_recovery_env_cfg,
    dog27_recovery_runner_cfg, recovered, standing_quality,
)

TORQUE_LIMITS = (15., 50., 3.)  # hip, thigh, wheels (N·m)
CALF_TORQUE_LIMIT = 33.  # N·m
# Default joint angles place each 0.097 m wheel center 0.37965 m below root.
PITCH14_STANDING_HEIGHT = .47665  # 1 mm nominal contact penetration
TARGET_SPEED = 8.  # rad/s
PREP_TARGET_SPEED = 3.
PREP_TIME = .22
FLIP_WINDOW = 2.0
TAKEOFF_WINDOW = .70
MIN_AIR_TIME = .08
STABLE_TIME = .30
ROTATION_TIME = .42


class FlipState:
    def __init__(self, env):
        self.step = -1
        self.pitch14 = False
        for name in ('start', 'height', 'apex', 'launch_angle', 'angle', 'best_angle', 'air_time', 'hold',
                     'lift_delta', 'rotation_delta', 'takeoff_pulse', 'completion_pulse', 'success_pulse',
                     'land_impact', 'rear_impulse', 'push_gate', 'peak_push_gate', 'front_unload', 'supported_extension', 'landing_order', 'smoothed_vz', 'com_vz', 'takeoff_vz', 'takeoff_pitch_rate', 'takeoff_pitch'):
            setattr(self, name, torch.zeros(env.num_envs, device=env.device))
        for name in ('airborne', 'landed', 'completed', 'success', 'invalid', 'was_grounded'):
            setattr(self, name, torch.zeros(env.num_envs, device=env.device, dtype=torch.bool))


def flip_state(env):
    if not hasattr(env, '_dog27_backflip'):
        env._dog27_backflip = FlipState(env)
    return env._dog27_backflip


@dataclass(kw_only=True)
class BackflipPositionActionCfg(RecoveryPositionActionCfg):
    def build(self, env):
        return BackflipPositionAction(self, env)


class BackflipPositionAction(RecoveryPositionAction):
    def process_actions(self, actions):
        # Observations at step n and the action they produce share this clock.
        state = flip_state(self._env)
        age = self._env.episode_length_buf[:, None] * self._env.step_dt - state.start[:, None]
        self.slow_targets = age < PREP_TIME
        if state.pitch14:
            preparing = (age >= 0.) & self.slow_targets
            residual = torch.where(preparing, .45, 1.)
        else:
            residual = torch.where(age < 0., .12, torch.where(self.slow_targets, .45, 1.))
        super().process_actions(actions.clamp(-1., 1.) * residual)

    def target_speed_limit(self):
        return torch.where(self.slow_targets, PREP_TARGET_SPEED, self.cfg.target_speed)


def reset_flip(env, env_ids, *, play, pitch14=False):
    tilt = (0., 0.) if pitch14 else (-.04, .04)
    mdp.reset_root_state_uniform(
        env, env_ids, pose_range={'roll': tilt, 'pitch': tilt,
                                  'yaw': (-math.pi, math.pi)})
    s = flip_state(env)
    for name, tensor in vars(s).items():
        if isinstance(tensor, torch.Tensor):
            tensor[env_ids] = 0
    s.pitch14 = pitch14
    wait = torch.empty_like(s.start[env_ids]).uniform_(.70, 1.50)
    idle = torch.rand_like(wait) < .20
    s.start[env_ids] = .85 if play else torch.where(idle, torch.inf, wait)


def flip_command(env):
    state = flip_state(env)
    age = env.episode_length_buf * env.step_dt - state.start
    active = (age >= 0.) & (age < FLIP_WINDOW)
    progress = (age / FLIP_WINDOW).clamp(0., 1.)
    if state.pitch14:
        progress = torch.where(active, progress, 0.)
    return torch.stack((active, progress), dim=1).float()


def update_flip(env):
    s = flip_state(env)
    if s.step == env.common_step_counter:
        return s
    s.step = env.common_step_counter
    dt = env.step_dt
    age = env.episode_length_buf * dt - s.start
    robot = env.scene['robot'].data
    height = robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    body_mass = robot.model.body_mass[:, robot.indexing.body_ids]
    vz = (body_mass * robot.body_com_lin_vel_w[..., 2]).sum(1) / body_mass.sum(1).clamp_min(1e-6)
    s.com_vz[:] = vz
    angular = robot.root_link_ang_vel_b
    wheels = env.scene['wheel_ground_contact'].data
    grounded = (wheels.found > 0).reshape(env.num_envs, 4, -1).any(dim=(1, 2))
    body_contact = (env.scene['flip_nonwheel_contact'].data.found > 0).flatten(1).any(1)

    s.height[:] = torch.where(age < 0, height, s.height)
    launch = (age >= PREP_TIME) & (age < TAKEOFF_WINDOW) & ~s.landed & ~s.invalid
    apex = torch.where(launch, torch.maximum(s.apex, (height - s.height).clamp(0., .65)), s.apex)
    s.lift_delta[:] = apex - s.apex
    s.apex[:] = apex
    clear = ~grounded & ~body_contact
    takeoff = launch & ~s.airborne & s.was_grounded & clear & (vz > .05)
    if s.pitch14:
        names = env.scene['wheel_ground_contact'].primary_names
        front = [names.index(name) for name in ('FR_foot', 'FL_foot')]
        rear = [names.index(name) for name in ('RR_foot', 'RL_foot')]
        contact = (wheels.found > 0).reshape(env.num_envs, 4, -1).any(2)
        vertical_force = wheels.force.reshape(env.num_envs, 4, -1, 3)[..., 2].sum(2).abs()
        weight = (body_mass.sum(1) * 9.81).clamp_min(1.)
        supported = launch & ~s.airborne & ~body_contact & contact[:, rear].any(1)
        front_clear = (~contact[:, front]).float().mean(1)
        front_load = vertical_force[:, front].sum(1) / weight
        unload = torch.maximum(front_clear, (1. - front_load / .35).clamp(0., 1.))
        rear_force = vertical_force[:, rear] / weight[:, None]
        support_score = (rear_force.sum(1) / .65).clamp(0., 1.)
        nose_up_rate = (-angular[:, 1] / 8.).clamp(0., 1.)
        s.front_unload[:] = supported * unload * support_score * nose_up_rate

        # Credit the rear-leg stroke while its wheel is transmitting force.
        rear_calf_ids, _ = env.scene['robot'].find_joints(
            ('RR_calf_joint', 'RL_calf_joint'), preserve_order=True,
        )
        extension = -(robot.joint_pos[:, rear_calf_ids].sign() * robot.joint_vel[:, rear_calf_ids])
        extension_score = (extension / 8.).clamp(0., 1.)
        grounded_stroke = (extension_score * contact[:, rear] * (rear_force / .35).clamp(0., 1.)).mean(1)
        decay = math.exp(-dt / .08)
        excess = (rear_force.sum(1) - .5).clamp(0., 2.)
        s.rear_impulse[:] = s.rear_impulse * decay + supported * front_clear * excess * dt
        rise = ((vz - s.smoothed_vz) / .35).clamp(0., 1.)
        s.smoothed_vz.lerp_(vz, 1. - decay)
        evidence = supported * unload * support_score * (.5 + .5 * rise)
        s.push_gate[:] = torch.maximum(s.push_gate * decay, evidence)
        s.peak_push_gate[:] = torch.maximum(s.peak_push_gate, s.push_gate)
        impulse_score = (s.rear_impulse / .02).clamp(0., 1.)
        s.supported_extension[:] = supported * front_clear * grounded_stroke * (
            .35 + .25 * impulse_score + .20 * rise + .20 * nose_up_rate
        )

        link_vz = robot.root_link_lin_vel_w[:, 2]
        takeoff = launch & ~s.airborne & clear & (vz > .10) & (link_vz > .25) & (height > s.height + .015)
    s.was_grounded[:] = grounded
    backward_rate = (-angular[:, 1]).clamp(-20., 20.)
    push_vz = link_vz if s.pitch14 else vz
    pushing_off = launch & ~s.airborne & grounded & ~body_contact & (push_vz > .25)
    s.launch_angle[:] = (s.launch_angle + pushing_off * backward_rate * dt).clamp(0., .65)
    s.takeoff_pulse[:] = takeoff
    s.takeoff_vz[:] = torch.where(takeoff, vz, s.takeoff_vz)
    s.takeoff_pitch_rate[:] = torch.where(takeoff, -angular[:, 1], s.takeoff_pitch_rate)
    gravity = robot.projected_gravity_b
    pitch = torch.atan2(gravity[:, 0], -gravity[:, 2])
    s.takeoff_pitch[:] = torch.where(takeoff, pitch, s.takeoff_pitch)
    s.airborne |= takeoff
    invalid = s.airborne & ~s.landed & body_contact
    newly_invalid = invalid & ~s.invalid
    s.invalid |= invalid
    flying = s.airborne & ~s.landed & ~s.invalid & clear & (age < FLIP_WINDOW)
    s.air_time += flying * dt
    s.angle += flying * backward_rate * dt
    best = torch.maximum(s.best_angle, s.angle.clamp(0., 2.*math.pi))
    s.rotation_delta[:] = best - s.best_angle
    s.best_angle[:] = best
    complete = (flying & ~s.completed & (s.angle >= 4.85)
                & (s.angle + s.launch_angle >= 5.50) & (s.air_time >= MIN_AIR_TIME))
    s.completion_pulse[:] = complete
    s.completed |= complete
    touch = s.airborne & ~s.landed & grounded
    if s.pitch14:
        front_touch = contact[:, front].any(1)
        rear_touch = contact[:, rear].any(1)
        rotation = s.angle + s.launch_angle
        # One event score at first touchdown. Include early front/body
        # strikes so moving the collision to a different link cannot pay.
        finished = s.completed & (rotation >= 5.65)
        good = touch & finished & front_touch & ~rear_touch & ~body_contact
        early = touch & ~finished
        body_first = newly_invalid & ~s.landed & (s.air_time > 0.)
        bad = early | body_first
        s.landing_order[:] = good.float() - bad.float()
    s.landed |= touch
    wheel_force = wheels.force.reshape(env.num_envs, 4, -1, 3).norm(dim=-1).amax(dim=(1, 2))
    s.land_impact[:] = touch * ((wheel_force - 350.).clamp_min(0.) / 350.).clamp_max(3.)
    return s


def launch_reward(env):
    s = update_flip(env)
    upward = (s.takeoff_vz / 2.).clamp(0., 1.)
    if s.pitch14:
        lift = (s.takeoff_vz / 2.5).clamp(0., 1.)
        spin = (s.takeoff_pitch_rate / 14.).clamp(0., 1.)
        quality = .1 * lift + .9 * torch.minimum(lift, spin)
        return (.20 * s.lift_delta + s.takeoff_pulse * quality) / env.step_dt
    backward = (s.takeoff_pitch_rate / 12.).clamp(0., 1.)
    quality = .45 * (upward + backward) + .60 * torch.minimum(upward, backward)
    return (.25*s.lift_delta + s.takeoff_pulse*quality) / env.step_dt


def rotation_reward(env):
    s = update_flip(env)
    return (s.rotation_delta + 2.*s.completion_pulse) / env.step_dt


def launch_drive(env):
    s = update_flip(env)
    robot = env.scene['robot'].data
    age = env.episode_length_buf * env.step_dt - s.start
    active = (age >= PREP_TIME) & (age < TAKEOFF_WINDOW) & ~s.airborne & ~s.invalid
    if s.pitch14:
        return active * (s.com_vz / 2.).clamp(0., 1.)
    upward = (robot.root_link_lin_vel_w[:, 2] / 2.).clamp(0., 1.)
    backward = (-robot.root_link_ang_vel_b[:, 1] / 12.).clamp(0., 1.)
    return active * upward * (.5 + .5*backward)


def front_push_reward(env):
    s = update_flip(env)
    age = env.episode_length_buf * env.step_dt - s.start
    active = (age >= PREP_TIME) & (age < TAKEOFF_WINDOW) & ~s.airborne & ~s.invalid
    sensor = env.scene['wheel_ground_contact']
    names = sensor.primary_names
    fr, fl = names.index('FR_foot'), names.index('FL_foot')
    force_z = sensor.data.force.reshape(env.num_envs, len(names), -1, 3)[..., 2]
    paired_support = force_z[:, (fr, fl)].abs().sum(2).amin(1)
    upward = env.scene['robot'].data.root_link_lin_vel_w[:, 2]
    return active * ((paired_support - 80.) / 120.).clamp(0., 1.) * (upward / 1.5).clamp(0., 1.)


def backward_pitch_reward(env):
    s = update_flip(env)
    age = env.episode_length_buf * env.step_dt - s.start
    driving = (age >= PREP_TIME) & (age < TAKEOFF_WINDOW) & ~s.airborne
    flying = s.airborne & (s.angle + s.launch_angle < 5.50)
    active = (driving | flying) & (age < FLIP_WINDOW) & ~s.landed & ~s.invalid
    pitch_rate = -env.scene['robot'].data.root_link_ang_vel_b[:, 1]
    gate = torch.where(s.airborne, 1., s.push_gate) if s.pitch14 else 1.
    return active * gate * (pitch_rate / 14.).clamp(-1., 1.)


def flip_orientation_cost(env):
    s = update_flip(env)
    active = s.airborne & ~s.landed & ~s.invalid
    progress = ((s.air_time - env.step_dt) / ROTATION_TIME).clamp(0., 1.)
    angle = torch.lerp(s.takeoff_pitch, torch.full_like(progress, -2.*math.pi), progress)
    if s.pitch14:
        # Lead measured air rotation by 20 deg, then hold the landing attitude.
        angle = (s.takeoff_pitch - s.best_angle - .35).clamp_min(-2. * math.pi)
    reference = torch.stack((angle.sin(), torch.zeros_like(angle), -angle.cos()), dim=1)
    gravity = env.scene['robot'].data.projected_gravity_b
    return active * (gravity - reference).square().sum(1)


def early_backwards_cost(env):
    s = update_flip(env)
    robot = env.scene['robot'].data
    age = env.episode_length_buf * env.step_dt - s.start
    active = (age >= 0.) & (age < TAKEOFF_WINDOW) & ~s.airborne & ~s.invalid
    w, x, y, z = robot.root_link_quat_w.unbind(1)
    yaw = torch.atan2(2. * (w * z + x * y), 1. - 2. * (y.square() + z.square()))
    vx, vy = robot.root_link_lin_vel_w[:, :2].unbind(1)
    rearward = (-(vx * yaw.cos() + vy * yaw.sin()) - .12).clamp(0., 1.)
    pitch = torch.atan2(robot.projected_gravity_b[:, 0], -robot.projected_gravity_b[:, 2])
    nose_down = ((pitch - .17) / .35).clamp(0., 1.)
    nose_up = ((-pitch - .17) / .35).clamp(0., 1.)
    early_spin = ((-robot.root_link_ang_vel_b[:, 1] - 1.) / 6.).clamp(0., 1.)
    premature = rearward.square() + nose_up.square() + early_spin.square()
    # Allow some backward lean while the rear wheels still support the robot.
    return active * (nose_down.square() + (1. - s.push_gate) * premature)


def supported_extension_reward(env):
    return update_flip(env).supported_extension


def front_unload_reward(env):
    return update_flip(env).front_unload


def air_tuck_cost(env, asset_cfg):
    s = update_flip(env)
    robot = env.scene[asset_cfg.name].data
    joints = robot.joint_pos[:, asset_cfg.joint_ids].reshape(env.num_envs, 4, 3)
    defaults = robot.default_joint_pos[:, asset_cfg.joint_ids].reshape(env.num_envs, 4, 3)
    target = defaults * joints.new_tensor((1., 1.65, 1.5))
    error = (joints - target).square().mean(dim=(1, 2))
    rotation = s.angle + s.launch_angle
    landing_blend = ((rotation - 4.2) / 1.2).clamp(0., 1.)
    return (s.airborne & ~s.landed & ~s.invalid) * (1. - landing_blend) * error


def front_reach_cost(env, asset_cfg):
    s = update_flip(env)
    robot = env.scene[asset_cfg.name].data
    joints = robot.joint_pos[:, asset_cfg.joint_ids].reshape(env.num_envs, 4, 3)[:, :2]
    defaults = robot.default_joint_pos[:, asset_cfg.joint_ids].reshape(env.num_envs, 4, 3)[:, :2]
    target = defaults * joints.new_tensor((1., .75, .85))
    rotation = s.angle + s.launch_angle
    landing_blend = ((rotation - 4.2) / 1.2).clamp(0., 1.)
    descending = s.com_vz < 0.
    return (s.airborne & ~s.landed & ~s.invalid & descending) * landing_blend * (
        joints - target
    ).square().mean(dim=(1, 2))


def landing_order_reward(env):
    return update_flip(env).landing_order / env.step_dt


def push_gate_metric(env):
    return flip_state(env).peak_push_gate


def landing_spin_cost(env):
    s = update_flip(env)
    robot = env.scene['robot'].data
    near_landing = s.completed & ~s.landed & ~s.invalid & (robot.root_link_lin_vel_w[:, 2] < 0.)
    return near_landing * (robot.root_link_ang_vel_b[:, 1] / 8.).square().clamp_max(4.)


def safety_reward_scale(env):
    progress = min(max((env.common_step_counter - 6000) / 30000, 0.), 1.)
    return .05 + .95*progress


def preload_reward(env):
    s = update_flip(env)
    age = env.episode_length_buf * env.step_dt - s.start
    active = (age >= 0.) & (age < PREP_TIME)
    robot = env.scene['robot'].data
    height = robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    descent = .06 * (age / PREP_TIME).clamp(0., 1.)
    height_error = (height - (s.height - descent)) / .05
    tilt_sq = robot.projected_gravity_b[:, :2].square().sum(1)
    vertical_error = (robot.root_link_lin_vel_w[:, 2] + .06/PREP_TIME) / .45
    wheels = env.scene['wheel_ground_contact'].data.found.reshape(env.num_envs, 4, -1)
    support = (wheels > 0).any(dim=2).all(dim=1)
    return active * support * torch.exp(-height_error.square() - 8.*tilt_sq - vertical_error.square())


def launch_contact_cost(env):
    s = update_flip(env)
    age = env.episode_length_buf * env.step_dt - s.start
    active = (age < TAKEOFF_WINDOW) & ~s.airborne
    wheels = env.scene['wheel_ground_contact'].data.force.reshape(env.num_envs, 4, -1, 3)
    force = wheels.norm(dim=-1).amax(dim=(1, 2))
    other_contact = (env.scene['flip_nonwheel_contact'].data.found > 0).flatten(1).any(1)
    prep_impact = (age < PREP_TIME) * ((force - 220.) / 220.).clamp(0., 2.)
    return active * (other_contact.float() + prep_impact)


def recovery_reward(env, asset_cfg):
    s = update_flip(env)
    stable = recovered(env, asset_cfg)
    active = s.landed & s.completed & ~s.invalid & (s.angle + s.launch_angle >= 5.65)
    s.hold[:] = torch.where(active & stable, s.hold + env.step_dt, 0.)
    new_success = (s.hold >= STABLE_TIME - 1e-6) & ~s.success
    s.success_pulse[:] = new_success
    s.success |= new_success
    return active * standing_quality(env, asset_cfg) + 4.*s.success_pulse / env.step_dt


def idle_standing_reward(env, asset_cfg):
    s = update_flip(env)
    age = env.episode_length_buf * env.step_dt - s.start
    holding = (age < 0) | ((age >= FLIP_WINDOW) & ~s.completed)
    robot = env.scene['robot'].data
    motion = robot.root_link_lin_vel_b.square().sum(1) + .20*robot.root_link_ang_vel_b.square().sum(1)
    return holding * standing_quality(env, asset_cfg) * torch.exp(-4.*motion)


def off_axis_cost(env):
    return env.scene['robot'].data.root_link_ang_vel_b[:, (0, 2)].square().sum(1).clamp_max(25.)


def idle_motion_cost(env, asset_cfg):
    state = flip_state(env)
    age = env.episode_length_buf * env.step_dt - state.start
    idle = (age < 0.) | (age >= FLIP_WINDOW)
    robot = env.scene[asset_cfg.name].data
    leg_pos = robot.joint_pos[:, asset_cfg.joint_ids]
    default_pos = robot.default_joint_pos[:, asset_cfg.joint_ids]
    pose = ((leg_pos - default_pos) / .25).square().mean(1)
    leg_speed = (robot.joint_vel[:, asset_cfg.joint_ids] / 2.).square().mean(1)
    base_speed = (robot.root_link_lin_vel_b / .25).square().sum(1)
    base_spin = (robot.root_link_ang_vel_b / .75).square().sum(1)
    # The wheels are passive damped actuators in this 12-action task.
    return idle * (pose + .25 * leg_speed + base_speed + base_spin).clamp_max(8.)


def action_jerk_cost(env):
    actions = env.action_manager
    return safety_reward_scale(env) * (
        actions.action - 2.*actions.prev_action + actions.prev_prev_action).square().mean(1)


def target_slew_cost(env):
    rates = env.action_manager.get_term('joint_pos').target_velocity
    return safety_reward_scale(env) * (rates / TARGET_SPEED).square().mean(1)


def joint_overspeed_cost(env, asset_cfg):
    robot = env.scene[asset_cfg.name].data
    excess = (robot.joint_vel[:, asset_cfg.joint_ids].abs() / 16. - 1.).clamp(0., 3.)
    return safety_reward_scale(env) * excess.square().mean(1)


def landing_impact_cost(env):
    return update_flip(env).land_impact / env.step_dt


def flip_completed(env):
    return flip_state(env).completed


def flip_succeeded(env):
    return flip_state(env).success


def air_time(env):
    return flip_state(env).air_time


def takeoff_vertical_speed(env):
    return flip_state(env).takeoff_vz


def takeoff_backward_speed(env):
    return flip_state(env).takeoff_pitch_rate


def backflip_robot_spec():
    spec = get_spec()
    # MuJoCo clamps total joint actuator torque after the DC motor model.
    # Override the URDF's 17 N·m cap for these four joints in this task.
    for leg in ('FR', 'FL', 'RR', 'RL'):
        spec.joint(f'{leg}_calf_joint').actfrcrange[:] = (-CALF_TORQUE_LIMIT, CALF_TORQUE_LIMIT)
    return spec


def dog27_backflip_env_cfg(play=False, *, pitch14=False):
    cfg = dog27_recovery_env_cfg(play=play)
    cfg.episode_length_s = 4.5
    cfg.scene.terrain.terrain_type = 'plane'
    cfg.scene.terrain.terrain_generator = None
    # Pitch14 starts at wheel contact in the shared Dog27 default stance.
    cfg.scene.entities['robot'].init_state.pos = (0., 0., PITCH14_STANDING_HEIGHT if pitch14 else .33)
    cfg.scene.entities['robot'].spec_fn = backflip_robot_spec
    cfg.scene.sensors = tuple(sensor for sensor in cfg.scene.sensors if sensor.name != 'terrain_scan')
    cfg.scene.sensors += (ContactSensorCfg(
        name='flip_nonwheel_contact',
        primary=ContactMatch(mode='geom', pattern='.*_collision', entity='robot',
                             exclude=(r'.*_wheel_collision',)),
        secondary=ContactMatch(mode='body', pattern='terrain'),
        fields=('found',), reduce='none', num_slots=1,
    ),)
    cfg.observations['critic'].terms.pop('height_scan')
    for group in cfg.observations.values():
        group.terms['flip_command'] = ObservationTermCfg(func=flip_command)
    legs = cfg.rewards['stable'].params['asset_cfg']
    action = cfg.actions['joint_pos']
    cfg.actions['joint_pos'] = BackflipPositionActionCfg(
        entity_name=action.entity_name, actuator_names=action.actuator_names,
        preserve_order=action.preserve_order, scale=action.scale,
        target_speed=TARGET_SPEED, settle_s=0.,
    )
    articulation = cfg.scene.entities['robot'].articulation
    for actuator, limit in zip(articulation.actuators, TORQUE_LIMITS, strict=True):
        actuator.effort_limit = actuator.saturation_effort = limit
    hip_and_calf, thigh, wheels = articulation.actuators
    hip = replace(hip_and_calf, target_names_expr=(r'.*_hip_joint',))
    calf = replace(
        hip_and_calf, target_names_expr=(r'.*_calf_joint',),
        effort_limit=CALF_TORQUE_LIMIT, saturation_effort=CALF_TORQUE_LIMIT,
    )
    articulation.actuators = (hip, thigh, calf, wheels)
    motors = cfg.events.get('motor_parameters')
    if motors is not None:
        motors.params['strength_range'] = (.85, 1.)
    cfg.events['reset_base'].func = reset_flip
    cfg.events["reset_base"].params = {"play": play}
    if pitch14:
        cfg.events["reset_base"].params["pitch14"] = True

    inherited = cfg.rewards
    cfg.rewards = {
        'idle_standing': RewardTermCfg(func=idle_standing_reward, weight=1.6, params={'asset_cfg': legs}),
        'preload': RewardTermCfg(func=preload_reward, weight=2.),
        'launch_contact': RewardTermCfg(func=launch_contact_cost, weight=-1.),
        'launch_drive': RewardTermCfg(func=launch_drive, weight=2.),
        'front_push': RewardTermCfg(func=front_push_reward, weight=.75),
        'backward_pitch': RewardTermCfg(func=backward_pitch_reward, weight=8.),
        'flip_orientation': RewardTermCfg(func=flip_orientation_cost, weight=-1.),
        'takeoff': RewardTermCfg(func=launch_reward, weight=2.),
        'rotation': RewardTermCfg(func=rotation_reward, weight=1.),
        'landing_recovery': RewardTermCfg(func=recovery_reward, weight=1., params={'asset_cfg': legs}),
        'landing_impact': RewardTermCfg(func=landing_impact_cost, weight=-.35),
        'landing_spin': RewardTermCfg(func=landing_spin_cost, weight=-.4),
        'off_axis_spin': RewardTermCfg(func=off_axis_cost, weight=-.08),
        'target_rate': RewardTermCfg(func=target_slew_cost, weight=-.20),
        'action_jerk': RewardTermCfg(func=action_jerk_cost, weight=-.08),
        'joint_overspeed': RewardTermCfg(func=joint_overspeed_cost, weight=-.30, params={'asset_cfg': legs}),
        **{k: inherited[k] for k in ('effort', 'action_rate', 'joint_limits')},
    }
    if pitch14:
        cfg.rewards['launch_drive'].weight = 1.5
        cfg.rewards['front_unload'] = RewardTermCfg(func=front_unload_reward, weight=2.)
        cfg.rewards['air_tuck'] = RewardTermCfg(
            func=air_tuck_cost, weight=-.8, params={'asset_cfg': legs},
        )
        cfg.rewards['front_reach'] = RewardTermCfg(
            func=front_reach_cost, weight=-.7, params={'asset_cfg': legs},
        )
        cfg.rewards['landing_order'] = RewardTermCfg(func=landing_order_reward, weight=1.5)
        cfg.rewards['supported_extension'] = RewardTermCfg(func=supported_extension_reward, weight=4.)
        del cfg.rewards['front_push']
        del cfg.rewards['landing_spin']
        cfg.rewards['early_backwards'] = RewardTermCfg(func=early_backwards_cost, weight=-2.)
        cfg.rewards['idle_motion'] = RewardTermCfg(
            func=idle_motion_cost, weight=-1., params={'asset_cfg': legs},
        )
    cfg.terminations['body_impact'] = TerminationTermCfg(
        func=illegal_contact, params={'sensor_name': 'nonwheel_ground_touch', 'force_threshold': 80.})
    cfg.metrics = {
        'flip_completed': MetricsTermCfg(func=flip_completed, reduce='last'),
        'flip_succeeded': MetricsTermCfg(func=flip_succeeded, reduce='last'),
        'air_time_s': MetricsTermCfg(func=air_time, reduce='last'),
        'takeoff_vertical_m_s': MetricsTermCfg(func=takeoff_vertical_speed, reduce='last'),
        'takeoff_backward_rad_s': MetricsTermCfg(func=takeoff_backward_speed, reduce='last'),
    }
    if pitch14:
        cfg.metrics['push_gate'] = MetricsTermCfg(func=push_gate_metric, reduce='last')
    return cfg


def dog27_backflip_runner_cfg():
    cfg = dog27_recovery_runner_cfg()
    cfg.experiment_name = 'dog27_backflip'
    return cfg
