"""Dog27 comparison task with the uw-backflip Go2 reward schedule."""

import torch
from mjlab.managers import MetricsTermCfg, RewardTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .backflip_env_cfg import (
    PREP_TIME, dog27_backflip_env_cfg, dog27_backflip_runner_cfg,
    flip_orientation_cost, preload_reward, reset_flip, safety_reward_scale, update_flip,
)

# Reference weights with phase-specific takeoff and rotation changes.
WEIGHTS = {
    'ang_vel_y': 5., 'front_takeoff': 1., 'preload': 2., 'ang_vel_z': -1., 'lin_vel_z': 20.,
    'orientation_control': -1., 'feet_height_before_backflip': -30.,
    'height_control': -10., 'default_pose': -5., 'actions_symmetry': -.1,
    'gravity_y': -10., 'feet_distance': -1., 'action_rate': -.01,
    'action_jerk': -.02, 'dof_vel_limits': -5., 'rotation_progress': 50.,
    'flip_completion': 500., 'flip_success': 500., 'recovery_upright': 5.,
    'recovery_height': 3., 'recovery_default_pose': 2., 'recovery_still': 2.,
    'recovery_feet_contact': 2., 'rear_leg_action_rate': -.03,
    'rear_leg_symmetry': -.5, 'recovery_dof_velocity': -.5,
    'head_clearance': -5., 'undesired_body_contact': -10., 'dof_pos_limits': -5.,
    'joint_target_limits': -.5, 'head_contact': -20., 'landing_impact': -3.,
}


class ReferenceState:
    def __init__(self, env):
        self.best_angle = torch.zeros(env.num_envs, device=env.device)
        self.front_impulse = torch.zeros((env.num_envs, 2), device=env.device)
        self.completed = torch.zeros_like(self.best_angle, dtype=torch.bool)
        self.succeeded = torch.zeros_like(self.completed)
        self.step = -1
        robot = env.scene['robot']
        names = env.action_manager.get_term('joint_pos').target_names
        self.right = [names.index(f'{leg}_{joint}_joint') for leg in ('FR', 'RR')
                      for joint in ('hip', 'thigh', 'calf')]
        self.left = [names.index(f'{leg}_{joint}_joint') for leg in ('FL', 'RL')
                     for joint in ('hip', 'thigh', 'calf')]
        self.rear = self.right[3:] + self.left[3:]
        wheel_names = env.scene['wheel_ground_contact'].primary_names
        self.front = [wheel_names.index(name) for name in ('FR_foot', 'FL_foot')]
        self.wheel_ids = robot.find_bodies(('FR_foot', 'FL_foot', 'RR_foot', 'RL_foot'),
                                         preserve_order=True)[0]
        self.nose = torch.tensor([.20, 0., 0.], device=env.device).expand(env.num_envs, -1)


def reference_state(env):
    if not hasattr(env, '_dog27_backflip_reference'):
        env._dog27_backflip_reference = ReferenceState(env)
    return env._dog27_backflip_reference


def reset_reference(env, env_ids, *, play):
    reset_flip(env, env_ids, play=play)
    state = reference_state(env)
    state.best_angle[env_ids] = 0.
    state.front_impulse[env_ids] = 0.
    state.completed[env_ids] = state.succeeded[env_ids] = False


def front_takeoff_score(impulse, vertical_speed, pitch_rate):
    support = (impulse.amin(1) / 12.).clamp(0., 1.)
    upward = (vertical_speed / 2.).clamp(0., 1.)
    backward = (pitch_rate / 10.).clamp(0., 1.)
    return 2.*upward + 2.*torch.minimum(support, upward) + 2.*torch.minimum(upward, backward)


def reference_terms(env):
    state = reference_state(env)
    if state.step == env.common_step_counter:
        return state.terms
    state.step = env.common_step_counter
    flip = update_flip(env)
    age = env.episode_length_buf * env.step_dt - flip.start
    # Map the end of Dog27's explicit preload to the original t=0.50 s.
    t = (age + .50 - PREP_TIME).clamp_min(0.)
    push = (t > .50) & (t < .75)
    rotation = flip.airborne & ~flip.landed & ~flip.invalid & ~flip.completed
    late = t >= 1.40

    robot = env.scene['robot'].data
    gravity = robot.projected_gravity_b
    height = robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    angular = robot.root_link_ang_vel_b
    linear = robot.root_link_lin_vel_w
    term = env.action_manager.get_term('joint_pos')
    joints = robot.joint_pos[:, term.target_ids]
    offsets = term._offset
    vel = robot.joint_vel[:, term.target_ids]
    error = joints - offsets
    actions = env.action_manager
    delta = actions.action - actions.prev_action

    wheel = env.scene['wheel_ground_contact'].data
    force = wheel.force.reshape(env.num_envs, 4, -1, 3)
    wheel_force = force.norm(dim=-1).amax(2)
    wheel_centres = robot.body_link_pos_w[:, state.wheel_ids]
    wheel_height = wheel_centres[..., 2] - env.scene.env_origins[:, None, 2] - .097
    body_wheels = quat_apply_inverse(
        robot.root_link_quat_w[:, None].expand(-1, 4, -1).reshape(-1, 4),
        (wheel_centres - robot.root_link_pos_w[:, None]).reshape(-1, 3),
    ).reshape(env.num_envs, 4, 3)
    body_force = env.scene['flip_nonwheel_contact'].data.force.norm(dim=-1).amax(1)
    wheel_support = (wheel.found > 0).flatten(1).any(1)
    grounded_push = push & wheel_support & (body_force <= 5.) & ~flip.airborne
    front_force = force[:, state.front, :, 2].abs().sum(2)
    state.front_impulse += grounded_push[:, None] * (front_force - 45.).clamp_min(0.) * env.step_dt
    departure_score = front_takeoff_score(state.front_impulse, flip.takeoff_vz, flip.takeoff_pitch_rate)
    trunk_force = env.scene['nonwheel_ground_touch'].data.force.norm(dim=-1).amax(1)
    # Dog27 has no separate head link. Use the front of the trunk as the head proxy.
    nose_height = height - (state.nose * gravity).sum(1)
    safety = safety_reward_scale(env)

    state.best_angle[:] = flip.best_angle
    completed_now = flip.completed & ~state.completed
    state.completed |= completed_now
    contact = wheel_force > 5.
    recovery = state.completed & flip.landed & ~flip.invalid & late
    succeeded_now = (recovery & ~state.succeeded & (flip.angle + flip.launch_angle >= 5.80)
                     & (-gravity[:, 2] >= .90)
                     & (height >= .24) & (angular[:, 1].abs() <= 2.)
                     & (error.abs().amax(1) <= .30) & (contact.sum(1) >= 3))
    state.succeeded |= succeeded_now

    bounds = robot.soft_joint_pos_limits[:, term.target_ids]
    raw_target = offsets + term.cfg.scale * actions.action
    pos_excess = (bounds[..., 0] - joints).clamp_min(0.) + (joints - bounds[..., 1]).clamp_min(0.)
    target_excess = (bounds[..., 0] - raw_target).clamp_min(0.) + (raw_target - bounds[..., 1]).clamp_min(0.)
    state.terms = {
        'ang_vel_y': (-angular[:, 1] / 14.).clamp(-1., 1.) * 7.2 * rotation,
        'front_takeoff': flip.takeoff_pulse * departure_score / env.step_dt,
        'preload': preload_reward(env),
        'ang_vel_z': angular[:, 2].abs(),
        'lin_vel_z': flip.com_vz.clamp(0., 3.) * grounded_push,
        'orientation_control': flip_orientation_cost(env),
        'feet_height_before_backflip': (wheel_height - .02).clamp_min(0.).sum(1) * (t < .50),
        'height_control': (height - .30).square() * ((t < .40) | late),
        'default_pose': error.square().sum(1) * ((age < 0.) | late),
        # Dog27's left/right thigh and calf joint signs are opposite.
        'actions_symmetry': (actions.action[:, state.right] + actions.action[:, state.left]).square().sum(1),
        'gravity_y': gravity[:, 1].square(),
        'feet_distance': body_wheels[..., 1].square().sum(1),
        'action_rate': delta.square().sum(1),
        'action_jerk': safety * (delta - (actions.prev_action - actions.prev_prev_action)).square().sum(1),
        'dof_vel_limits': safety * (vel.abs()/24. - 1.).clamp(0., 4.).square().sum(1),
        'rotation_progress': flip.rotation_delta,
        'flip_completion': completed_now,
        'flip_success': succeeded_now,
        'recovery_upright': recovery * torch.exp(-4.*gravity[:, :2].square().sum(1)),
        'recovery_height': recovery * torch.exp(-((height - .30)/.10).square()),
        'recovery_default_pose': recovery * torch.exp(-error.square().mean(1)/.09),
        'recovery_still': recovery * torch.exp(-.5*(angular.square().sum(1) + .25*linear.square().sum(1))),
        'recovery_feet_contact': recovery * contact.float().mean(1),
        'rear_leg_action_rate': (t > .50) * safety * delta[:, state.rear].square().sum(1),
        'rear_leg_symmetry': (t > .50) * safety * (
            joints[:, state.right[3:]] + joints[:, state.left[3:]]).square().sum(1),
        'recovery_dof_velocity': late * safety * (vel.abs()/10.).clamp_max(2.).square().sum(1),
        'head_clearance': safety * ((.08 - nose_height)/.08).clamp_min(0.).square(),
        'undesired_body_contact': safety * (body_force/100.).clamp_max(5.),
        'dof_pos_limits': safety * pos_excess.sum(1),
        'joint_target_limits': safety * target_excess.square().sum(1),
        'head_contact': safety * (nose_height < .08) * (trunk_force/40.).clamp_max(5.),
        'landing_impact': late * safety * ((wheel_force.amax(1) - 350.)/350.).clamp(0., 5.).square(),
    }
    return state.terms


def reference_reward(env, name):
    return reference_terms(env)[name]


def reference_completed(env):
    return reference_state(env).completed


def reference_succeeded(env):
    return reference_state(env).succeeded


def reference_angle(env):
    return reference_state(env).best_angle


def front_impulse(env, index):
    return reference_state(env).front_impulse[:, index]


def dog27_backflip_reference_env_cfg(play=False):
    cfg = dog27_backflip_env_cfg(play=play)
    cfg.events['reset_base'].func = reset_reference
    contact = next(sensor for sensor in cfg.scene.sensors if sensor.name == 'flip_nonwheel_contact')
    contact.fields = ('found', 'force')
    contact.reduce = 'netforce'
    cfg.rewards = {name: RewardTermCfg(func=reference_reward, weight=weight, params={'name': name})
                   for name, weight in WEIGHTS.items()}
    cfg.metrics.update(
        flip_completed=MetricsTermCfg(func=reference_completed, reduce='last'),
        flip_succeeded=MetricsTermCfg(func=reference_succeeded, reduce='last'),
        reference_angle_rad=MetricsTermCfg(func=reference_angle, reduce='last'),
        front_right_impulse_ns=MetricsTermCfg(func=front_impulse, reduce='last', params={'index': 0}),
        front_left_impulse_ns=MetricsTermCfg(func=front_impulse, reduce='last', params={'index': 1}),
    )
    return cfg


def dog27_backflip_reference_runner_cfg():
    cfg = dog27_backflip_runner_cfg()
    cfg.experiment_name = 'dog27_backflip_reference'
    return cfg
