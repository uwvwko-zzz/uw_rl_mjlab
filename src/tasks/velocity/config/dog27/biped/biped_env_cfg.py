"""Commanded rear-wheel balancing and rolling on flat ground for Dog27."""

from dataclasses import dataclass
from functools import lru_cache
import math

import mujoco
import numpy as np
import torch
from mjlab.envs import mdp
from mjlab.managers import (
    EventTermCfg, MetricsTermCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg,
    TerminationTermCfg,
)
from mjlab.managers.command_manager import CommandTerm
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz

from src.assets.robots.dog27.dog27_constants import (
    DOG27_LEG_JOINT_NAMES, DOG27_WHEEL_JOINT_NAMES, get_spec,
)
from src.assets.robots.dog27.pose import DEFAULT_ANGLES

from ..locomotion.env_cfgs import dog27_flat_blind_env_cfg
from ..posture.mdp.posture import (
    PostureCommand, PostureCommandCfg, PostureJointPositionAction, PostureJointPositionActionCfg,
)
from ..locomotion.rl_cfg import dog27_blind_ppo_runner_cfg

STAND_HEIGHT = .47665
BENT_PROGRESS = .55
BENT_PITCH = -1.30
BENT_ANGLES = (*DEFAULT_ANGLES[:6], 0., -.29, 1.65, 0., .29, -1.65)
BIPED_PITCH = -1.48
# With a 0.50 rad knee bend, nominal FK places COM over the rear axle.
BIPED_ANGLES = (*DEFAULT_ANGLES[:6], 0., .88, .50, 0., -.88, -.50)
LEG_TARGET_SPEED = 3.0
BIPED_LONGITUDINAL_LIMIT = .50
SUPPORT_HOLD_S = .16
SUPPORT_PITCH_MIN = math.radians(65.)
PITCH_LOOKAHEAD = math.radians(18.)
WHEEL_LEGS = ('FR', 'FL', 'RR', 'RL')


def reference_fractions(progress):
    return (progress / BENT_PROGRESS).clip(0., 1.), (
        (progress - BENT_PROGRESS) / (1. - BENT_PROGRESS)
    ).clip(0., 1.)


def nose_up_pitch(gravity):
    return torch.atan2(-gravity[:, 0], -gravity[:, 2])


@lru_cache(maxsize=1)
def reference_heights():
    """Find base heights that put the lowest nominal wheel tangent to the floor."""
    model = get_spec().compile()
    data = mujoco.MjData(model)
    geoms = [model.geom(f'{leg}_wheel_collision').id for leg in WHEEL_LEGS]
    radius, half_width = model.geom_size[geoms, :2].T
    stand, bent, biped = map(np.asarray, (DEFAULT_ANGLES, BENT_ANGLES, BIPED_ANGLES))
    heights = []
    for rise, extension in zip(*reference_fractions(np.linspace(0., 1., 101)), strict=True):
        pitch = BENT_PITCH * rise + (BIPED_PITCH - BENT_PITCH) * extension
        angles = stand + (bent - stand) * rise + (biped - bent) * extension
        data.joint('floating_base').qpos[:] = (0., 0., 0., math.cos(pitch / 2), 0., math.sin(pitch / 2), 0.)
        for name, angle in zip(DOG27_LEG_JOINT_NAMES, angles, strict=True):
            data.joint(name).qpos[:] = angle
        mujoco.mj_forward(model, data)
        axis_z = np.abs(data.geom_xmat[geoms, 8])
        extent = radius * np.sqrt(np.maximum(0., 1. - axis_z**2)) + half_width * axis_z
        heights.append(float(np.max(extent - data.geom_xpos[geoms, 2])))
    return tuple(heights)


class BipedMode(PostureCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.bent = self.stand.new_tensor(BENT_ANGLES)
        self.biped = self.stand.new_tensor(BIPED_ANGLES)
        self._heights = self.stand.new_tensor(reference_heights())
        self._support_time = torch.zeros_like(self.command[:, 1])
        self._robot = env.scene['robot']
        self._wheel_sensor = env.scene['wheel_ground_contact']
        names = self._wheel_sensor.primary_names
        self._wheel_ids = [names.index(f'{leg}_foot') for leg in WHEEL_LEGS]

    @property
    def wheel_contacts(self):
        found = self._wheel_sensor.data.found
        contacts = (found.reshape(self.num_envs, 4, -1) > 0).any(2)
        return contacts[:, self._wheel_ids]

    @property
    def reference_pitch(self):
        rise, extension = reference_fractions(self.command[:, 1])
        return BENT_PITCH * rise + (BIPED_PITCH - BENT_PITCH) * extension

    @property
    def reference_height(self):
        index = self.command[:, 1] * (len(self._heights) - 1)
        lo = index.long().clamp_max(len(self._heights) - 2)
        return torch.lerp(self._heights[lo], self._heights[lo + 1], index - lo)

    @property
    def reference(self):
        rise, extension = reference_fractions(self.command[:, 1:2])
        return self.stand + (self.bent - self.stand) * rise + (self.biped - self.bent) * extension

    def compute(self, dt, env_ids=None):
        CommandTerm.compute(self, dt, env_ids)
        ids = slice(None) if env_ids is None else env_ids
        mode, progress = self.command[ids].unbind(1)
        rising = mode > .5
        contacts = self.wheel_contacts[ids]
        rear_support = contacts[:, 2:].all(1) & ~contacts[:, :2].any(1)
        gravity = self._robot.data.projected_gravity_b[ids]
        nose_up = nose_up_pitch(gravity)
        tipping_speed = self._robot.data.root_link_ang_vel_b[ids, :2].norm(dim=1)
        stable = rising & rear_support & (nose_up >= SUPPORT_PITCH_MIN) & (nose_up < 1.65)
        stable &= (gravity[:, 1].abs() < .20) & (tipping_speed < 1.)
        support_time = (self._support_time[ids] + dt).clamp_max(SUPPORT_HOLD_S)
        support_time = torch.where(stable, support_time, 0.)
        self._support_time[ids] = support_time
        confirmed = support_time >= SUPPORT_HOLD_S - 1e-6

        # Raise the target only a little ahead of the body while acquiring rear support.
        rise_target = BENT_PROGRESS * ((nose_up + PITCH_LOOKAHEAD) / -BENT_PITCH).clamp(0., 1.)
        rise_target = torch.maximum(progress, rise_target)
        at_bent_pose = progress >= BENT_PROGRESS - 1e-6
        extending = at_bent_pose & rear_support & (confirmed | (progress > BENT_PROGRESS))
        target = torch.where(rising, torch.where(extending, 1., rise_target), 0.)
        delta = dt / self.cfg.transition_seconds
        # On the way down, pass through the bent pose before lowering the front wheels.
        descent_target = torch.where(progress > BENT_PROGRESS, BENT_PROGRESS, 0.)
        target = torch.where(rising, target, descent_target)
        self._command[ids, 1] = progress + (target - progress).clamp(min=-delta, max=delta)

    def reset(self, env_ids):
        extras = super().reset(env_ids)
        progress = self._env._dog27_biped_seed_progress[env_ids]
        self._command[env_ids, 0] = (progress > 0.).float()
        self._command[env_ids, 1] = progress
        self._support_time[env_ids] = 0.
        return extras

    def create_gui(self, name, server, get_env_idx, on_change=None, request_action=None):
        with server.gui.add_folder("Dog27 balance"):
            selector = server.gui.add_dropdown("Stance", ("Four wheels", "Rear wheels"))

        @selector.on_update
        def _(_event):
            self.set_mode(int(selector.value == "Rear wheels"), get_env_idx())


@dataclass(kw_only=True)
class BipedModeCfg(PostureCommandCfg):
    def build(self, env):
        return BipedMode(self, env)


class BipedVelocity(UniformVelocityCommand):
    @property
    def command(self):
        mode = self._env.command_manager.get_command('posture')
        biped = mode[:, 0] > .5
        switching = (mode[:, 0] - mode[:, 1]).abs() > .05
        vx, vy, yaw = self.vel_command_b.unbind(1)
        ranges = self.cfg.ranges
        return (~switching)[:, None] * torch.stack((
            torch.where(
                biped, vx.clamp(-BIPED_LONGITUDINAL_LIMIT, BIPED_LONGITUDINAL_LIMIT),
                vx.clamp(*ranges.lin_vel_x),
            ),
            torch.where(biped, 0., vy.clamp(*ranges.lin_vel_y)),
            torch.where(biped, yaw.clamp(-.60, .60), yaw.clamp(*ranges.ang_vel_z)),
        ), dim=1)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # Half of non-idle draws are single-axis commands, including reverse.
        axis = torch.randint(0, 6, (len(env_ids), 1), device=self.device)
        mask = (axis >= 3) | (axis == torch.arange(3, device=self.device))
        self.vel_command_b[env_ids] *= mask

    def _update_metrics(self):
        interval = self.cfg.resampling_time_range[1] / self._env.step_dt
        self.metrics['error_vel_xy'] += (self.command[:, :2] - planar_velocity(self.robot.data)).norm(dim=1) / interval
        self.metrics['error_vel_yaw'] += (
            self.command[:, 2] - self.robot.data.root_link_ang_vel_w[:, 2]
        ).abs() / interval


@dataclass(kw_only=True)
class BipedVelocityCfg(UniformVelocityCommandCfg):
    def build(self, env):
        return BipedVelocity(self, env)


class BipedLegAction(PostureJointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._target = torch.zeros_like(self.raw_action)

    def process_actions(self, actions):
        super().process_actions(actions.clamp(-1., 1.))
        measured = self._entity.data.joint_pos[:, self.target_ids]
        previous = torch.where(self._env.episode_length_buf[:, None] == 0, measured, self._target)
        limit = LEG_TARGET_SPEED * self._env.step_dt
        self._target[:] = previous + (self._processed_actions - previous).clamp(-limit, limit)
        self._processed_actions = self._target


@dataclass(kw_only=True)
class BipedLegActionCfg(PostureJointPositionActionCfg):
    def build(self, env):
        return BipedLegAction(self, env)


def seed_biped_state(env, env_ids, *, play):
    if not hasattr(env, '_dog27_biped_seed_progress'):
        env._dog27_biped_seed_progress = torch.zeros(env.num_envs, device=env.device)
        env._dog27_biped_hold = torch.zeros(env.num_envs, device=env.device)
        env._dog27_biped_reached = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env._dog27_biped_seed_progress[env_ids] = 0.
    env._dog27_biped_hold[env_ids] = 0.
    env._dog27_biped_reached[env_ids] = False
    if play:
        return
    ids = env_ids[torch.rand(len(env_ids), device=env.device) < .25]
    bent = torch.rand(len(ids), device=env.device) < .5
    robot = env.scene['robot']
    root = robot.data.default_root_state[ids].clone()
    root[:, :3] = env.scene.env_origins[ids]
    heights = reference_heights()
    root[:, 2] += torch.where(bent, heights[round(BENT_PROGRESS * (len(heights) - 1))], heights[-1]) - .001
    yaw = torch.rand(len(ids), device=env.device) * (2. * math.pi)
    pitch = torch.where(bent, BENT_PITCH, BIPED_PITCH)
    root[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(yaw), pitch, yaw)
    root[:, 7:] = 0.
    joint_ids, _ = robot.find_joints(DOG27_LEG_JOINT_NAMES, preserve_order=True)
    q = torch.where(bent[:, None], root.new_tensor(BENT_ANGLES), root.new_tensor(BIPED_ANGLES))
    robot.write_root_state_to_sim(root, env_ids=ids)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=joint_ids, env_ids=ids)
    env._dog27_biped_seed_progress[ids] = torch.where(bent, BENT_PROGRESS, 1.)


def planar_velocity(robot):
    yaw = robot.heading_w
    vx, vy = robot.root_link_lin_vel_w[:, :2].unbind(1)
    return torch.stack((vx * yaw.cos() + vy * yaw.sin(), -vx * yaw.sin() + vy * yaw.cos()), dim=1)


def biped_fell_over(env):
    gravity = env.scene['robot'].data.projected_gravity_b
    mode, progress = env.command_manager.get_command('posture').unbind(1)
    pitch = nose_up_pitch(gravity)
    rearing = (mode > .5) | (progress > 0.)
    safe_rear_tilt = rearing & (pitch > 0.) & (pitch < math.radians(105.))
    safe_rear_tilt &= gravity[:, 1].abs() < math.sin(math.radians(45.))
    return (gravity[:, 2] > -math.cos(math.radians(70.))) & ~safe_rear_tilt


def reward_terms(env, *, legs, wheels, rear):
    # Observation/reward code shares a single set of tracking errors per step.
    if getattr(env, '_dog27_biped_reward_step', -1) == env.common_step_counter:
        return env._dog27_biped_rewards
    robot = env.scene['robot'].data
    posture = env.command_manager.get_term('posture')
    mode, blend = posture.command.unbind(1)
    command = env.command_manager.get_command('twist')
    rise, extension = reference_fractions(blend)
    pitch = posture.reference_pitch
    gravity_target = torch.stack((pitch.sin(), torch.zeros_like(pitch), -pitch.cos()), dim=1)
    gravity_error = (robot.projected_gravity_b - gravity_target).square().sum(1)
    height = robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    height_error = (height - posture.reference_height).square()
    angles = robot.joint_pos[:, legs.joint_ids]
    pose_error = (angles - posture.reference).square().mean(1)
    velocity = planar_velocity(robot)
    spin = robot.root_link_ang_vel_w
    contacts = posture.wheel_contacts
    front = contacts[:, :2].float().mean(1)
    hind = contacts[:, 2:].float().mean(1)
    stationary = (command.abs().amax(1) < .04) & ((mode - blend).abs() < .05)
    zero_command = (command == 0.).all(1) & ((mode - blend).abs() < .05)
    valid_tilt = (1. - gravity_error / .45).clamp(0., 1.)
    movement = (command.abs().amax(1) >= .04) * valid_tilt
    rear_pos = robot.body_link_pos_w[:, rear.body_ids].mean(1)
    mass = robot.model.body_mass[:, robot.indexing.body_ids]
    center = (robot.body_com_pos_w * mass[..., None]).sum(1) / mass.sum(1, keepdim=True).clamp_min(1e-6)
    balance_offset = (center[:, :2] - rear_pos[:, :2]).square().sum(1)
    rear_knees = angles[:, (8, 11)].abs()
    rear_knee_error = (rear_knees - .50).square().mean(1)
    leg_speed = robot.joint_vel[:, legs.joint_ids].square().mean(1)
    wheel_speed = robot.joint_vel[:, wheels.joint_ids].square().mean(1)
    actions = env.action_manager.action
    jerk = actions - 2. * env.action_manager.prev_action + env.action_manager.prev_prev_action
    balanced = ((mode > .5) & (blend > .95) & (hind == 1.) & (front == 0.)
                & (gravity_error < .0304) & (height_error < .06**2)
                & (rear_knees.amax(1) <= .80))
    started_on_four = env._dog27_biped_seed_progress == 0.
    held = balanced & started_on_four & (spin[:, :2].norm(dim=1) < .8)
    env._dog27_biped_hold[:] = torch.where(held, env._dog27_biped_hold + env.step_dt, 0.)
    env._dog27_biped_reached |= env._dog27_biped_hold >= .30 - 1e-6
    env._dog27_biped_rewards = {
        'orientation': torch.exp(-gravity_error / (.20 - .11 * extension)),
        'height': torch.exp(-height_error / (.018 - .008 * extension)),
        'pose': torch.exp(-pose_error / .18),
        'rear_support': hind,
        'front_clearance': rise.square() * (1. - front) * hind * valid_tilt,
        'balance': rise.square() * (1. - front) * hind * torch.exp(-balance_offset / .025),
        'rear_leg_extension': extension.square() * (1. - front) * hind * torch.exp(-rear_knee_error / .16),
        'planar_tracking': movement * torch.exp(-(velocity - command[:, :2]).square().sum(1) / .07),
        'yaw_tracking': movement * torch.exp(-(spin[:, 2] - command[:, 2]).square() / .18),
        'idle_motion': stationary * (velocity.square().sum(1) / .10 + spin.square().sum(1) / 1.5
                                     + leg_speed / 16. + wheel_speed / 100.).clamp_max(8.),
        'idle_action_jerk': stationary * jerk.square().mean(1),
        'zero_pose': zero_command * (angles - posture.reference).square().sum(1),
        'zero_planar': zero_command * torch.exp(-velocity.square().sum(1) / .25),
        'zero_yaw': zero_command * torch.exp(-spin[:, 2].square() / .50),
        'zero_wheel_roll': zero_command * torch.exp(-wheel_speed / 64.),
        'bent_support_from_four_wheels': started_on_four & (mode > .5) & (blend > BENT_PROGRESS),
        'biped_balanced': balanced,
        'biped_from_four_wheels': env._dog27_biped_reached,
    }
    env._dog27_biped_reward_step = env.common_step_counter
    return env._dog27_biped_rewards


def biped_term(env, name, legs, wheels, rear):
    return reward_terms(env, legs=legs, wheels=wheels, rear=rear)[name]


def dog27_biped_env_cfg(play=False):
    cfg = dog27_flat_blind_env_cfg(play=play)
    cfg.episode_length_s = 24. if not play else int(1e9)
    cfg.curriculum = {}
    cfg.scene.entities['robot'].init_state.pos = (0., 0., STAND_HEIGHT)
    cfg.events['reset_base'].func = mdp.reset_root_state_uniform
    cfg.events['reset_base'].params = {'pose_range': {}}
    cfg.events.pop('push_robot', None)
    cfg.events['biped_seed'] = EventTermCfg(func=seed_biped_state, mode='reset', params={'play': play})
    cfg.commands = {
        'posture': BipedModeCfg(resampling_time_range=(5., 8.), transition_seconds=2.0),
        'twist': BipedVelocityCfg(
            entity_name='robot', resampling_time_range=(2.5, 4.5), rel_standing_envs=.35,
            debug_vis=True,
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-.45, .65), lin_vel_y=(-.3, .3), ang_vel_z=(-.8, .8),
            ),
        ),
    }
    cfg.actions['joint_pos'] = BipedLegActionCfg(
        entity_name='robot', actuator_names=DOG27_LEG_JOINT_NAMES, preserve_order=True, scale=.35,
    )
    for group in cfg.observations.values():
        group.terms.pop('phase', None)
        group.terms['biped_mode'] = ObservationTermCfg(
            func=mdp.generated_commands, params={'command_name': 'posture'},
        )
    geometry = {
        'legs': SceneEntityCfg('robot', joint_names=DOG27_LEG_JOINT_NAMES, preserve_order=True),
        'wheels': SceneEntityCfg('robot', joint_names=DOG27_WHEEL_JOINT_NAMES),
        'rear': SceneEntityCfg('robot', body_names=('RR_foot', 'RL_foot')),
    }
    inherited = cfg.rewards
    cfg.rewards = {
        name: RewardTermCfg(func=biped_term, weight=weight, params={'name': name, **geometry})
        for name, weight in {
            'orientation': 5., 'height': 2., 'pose': 1., 'rear_support': .5,
            'front_clearance': 1.5, 'balance': 1.5, 'rear_leg_extension': 1.5,
            'planar_tracking': 3.,
            'yaw_tracking': 1.5, 'idle_motion': -1.0, 'idle_action_jerk': -.25,
            'zero_pose': -1., 'zero_planar': 1., 'zero_yaw': 1., 'zero_wheel_roll': .35,
        }.items()
    }
    cfg.rewards.update({name: inherited[name] for name in ('action_rate_l2', 'joint_pos_limits')})
    cfg.terminations['fell_over'] = TerminationTermCfg(func=biped_fell_over)
    cfg.terminations['illegal_contact'].params['force_threshold'] = 70.
    cfg.metrics = {
        'bent_support_from_four_wheels': MetricsTermCfg(
            func=biped_term, params={'name': 'bent_support_from_four_wheels', **geometry},
        ),
        'biped_balanced': MetricsTermCfg(
            func=biped_term, params={'name': 'biped_balanced', **geometry},
        ),
        'biped_from_four_wheels': MetricsTermCfg(
            func=biped_term, params={'name': 'biped_from_four_wheels', **geometry}, reduce='last',
        ),
    }
    return cfg


def dog27_biped_runner_cfg():
    cfg = dog27_blind_ppo_runner_cfg()
    cfg.experiment_name = 'dog27_biped'
    cfg.clip_actions = 1.
    return cfg
