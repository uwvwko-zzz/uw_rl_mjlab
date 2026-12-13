"""One-shot 360 degree barrel roll and recovery on flat ground."""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from mjlab.envs import mdp
from mjlab.managers import MetricsTermCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg

from src.assets.robots.dog27.dog27_constants import DOG27_LEG_JOINT_NAMES, DOG27_WHEEL_JOINT_NAMES
from src.assets.robots.dog27.posture import STAND_BASE_HEIGHT

from ..locomotion.env_cfgs import dog27_flat_blind_env_cfg
from ..greeting.greeting_env_cfg import GreetingCommand, GreetingCommandCfg, smoothstep
from ..recovery.recovery_env_cfg import RecoveryPositionActionCfg
from ..locomotion.rl_cfg import dog27_blind_ppo_runner_cfg

ROLL_START_S = .50
ROLL_DEADLINE_S = 2.55
FULL_ROLL = 2. * math.pi


def roll_angle(gravity):
    return torch.atan2(-gravity[:, 1], -gravity[:, 2])


class SideRollCommand(GreetingCommand):
    preparation_s = ROLL_START_S
    max_rotation_step = .40
    gui_title = 'Dog27 横向翻滚'
    gui_button = '侧滚一次'
    duration_s = 3.75

    def rotation_window(self, active):
        return active

    def angle_reward_window(self, rolling):
        return rolling

    def progress_reward_scale(self):
        return 1.

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous_angle = torch.zeros_like(self.age)
        self.rotation = torch.zeros_like(self.age)
        self.best_rotation = torch.zeros_like(self.age)
        self.stable_time = torch.zeros_like(self.age)
        self.turned = torch.zeros_like(self.age, dtype=torch.bool)
        self.finished = torch.zeros_like(self.age, dtype=torch.bool)

    def trigger(self, env_ids):
        ids = env_ids[self.start_step[env_ids] < 0]
        self.start_step[ids] = self._env.episode_length_buf[ids]
        self.previous_angle[ids] = roll_angle(self._env.scene['robot'].data.projected_gravity_b[ids])
        self.rotation[ids] = 0.
        self.best_rotation[ids] = 0.
        self.stable_time[ids] = 0.
        self.turned[ids] = False
        self.finished[ids] = False

    def reset(self, env_ids):
        self.rotation[env_ids] = 0.
        self.best_rotation[env_ids] = 0.
        self.stable_time[env_ids] = 0.
        self.turned[env_ids] = False
        self.finished[env_ids] = False
        return super().reset(env_ids)


@dataclass(kw_only=True)
class SideRollCommandCfg(GreetingCommandCfg):
    def build(self, env):
        return SideRollCommand(self, env)


def roll_terms(env, *, legs, wheels):
    if getattr(env, '_dog27_side_roll_step', -1) == env.common_step_counter:
        return env._dog27_side_roll_terms

    robot = env.scene['robot'].data
    term = env.command_manager.get_term('side_roll')
    active = term.command[:, 0] > 0
    age = term.age
    gravity = robot.projected_gravity_b
    angle = roll_angle(gravity)
    delta = angle - term.previous_angle
    delta = torch.atan2(delta.sin(), delta.cos())
    # Roll is measured about the forward axis. Pitching nearly vertical makes
    # the gravity projection ill-conditioned, so such steps give no progress.
    trackable = gravity[:, 1:].square().sum(1) > .5
    rotation_step = torch.where(
        term.rotation_window(active) & trackable & (delta.abs() < term.max_rotation_step),
        delta, 0.,
    )
    term.rotation.add_(rotation_step)
    term.previous_angle.copy_(angle)
    attempt = active & (age < ROLL_DEADLINE_S) & ~term.turned
    limited_rotation = torch.where(attempt, term.rotation.clamp(0., FULL_ROLL), 0.)
    previous_best = term.best_rotation.clone()
    new_progress = (limited_rotation - previous_best).clamp_min(0.)
    torch.maximum(term.best_rotation, limited_rotation, out=term.best_rotation)

    prep = active & (age < term.preparation_s)
    rolling = attempt & ~prep
    turned_now = attempt & (term.rotation >= FULL_ROLL - .20) & (gravity[:, 2] < -.94)
    term.turned.logical_or_(turned_now)
    recovery = active & term.turned
    milestones = [(previous_best < angle) & (term.best_rotation >= angle)
                  for angle in (.5 * math.pi, math.pi, 1.5 * math.pi)]
    progress_scale = term.progress_reward_scale()
    # Latch the next quarter-turn from achieved progress, even if the robot
    # subsequently rolls backwards. All stages share the same error scale.
    quarter_turn = .5 * math.pi
    next_stage = (term.best_rotation / quarter_turn).floor().add(1).clamp_max(4.)
    stage_gap = (next_stage * quarter_turn - term.rotation).clamp_min(0.)
    huber_width = .25
    stage_error = F.smooth_l1_loss(
        stage_gap / quarter_turn, torch.zeros_like(stage_gap), reduction='none',
        beta=huber_width,
    )
    # Offset the stages so crossing a milestone never increases the cost.
    stage_error += (4. - next_stage) * (1. - .5 * huber_width)
    stage_error /= 4. * (1. - .5 * huber_width)
    crouch_height = STAND_BASE_HEIGHT - .13 * smoothstep(age / ROLL_START_S)
    base_height = robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    leg_error = (robot.joint_pos[:, legs.joint_ids] - robot.default_joint_pos[:, legs.joint_ids]).square().mean(1)
    wheel_speed_sq = robot.joint_vel[:, wheels.joint_ids].square().mean(1)
    leg_speed_sq = robot.joint_vel[:, legs.joint_ids].square().mean(1)
    linear = robot.root_link_lin_vel_b
    angular = robot.root_link_ang_vel_b
    contacts = env.scene['wheel_ground_contact'].data.found.reshape(env.num_envs, 4, -1)
    wheel_contact = (contacts > 0).any(2).float().mean(1)
    stable = (
        (gravity[:, 2] < -.94) & (wheel_contact == 1.)
        & ((base_height - STAND_BASE_HEIGHT).abs() < .065) & (leg_error < .12**2)
        & (linear.norm(dim=1) < .20) & (angular.norm(dim=1) < .50)
        & (wheel_speed_sq < 1.5**2)
    )
    full_rotation = (term.rotation - FULL_ROLL).abs() < .40
    term.stable_time.copy_(torch.where(
        recovery & term.turned & full_rotation & stable, term.stable_time + env.step_dt, 0.
    ))
    completed = (term.stable_time >= .20 - 1e-6) & ~term.finished
    term.finished.logical_or_(completed)
    stand = (~active | recovery).float()
    effort = (robot.actuator_force / 40.).square().mean(1)
    terms = {
        'prepare_height': prep * torch.exp(-((base_height - crouch_height) / .07).square()),
        'roll_stage_error': term.angle_reward_window(rolling) * stage_error,
        'roll_progress': progress_scale * attempt * new_progress / (FULL_ROLL * env.step_dt),
        'roll_reversal': progress_scale * rolling * (-rotation_step).clamp_min(0.) / (FULL_ROLL * env.step_dt),
        'pass_90': progress_scale * attempt * milestones[0] / env.step_dt,
        'pass_180': progress_scale * attempt * milestones[1] / env.step_dt,
        'pass_270': progress_scale * attempt * milestones[2] / env.step_dt,
        'full_turn': progress_scale * turned_now.float() / env.step_dt,
        'off_axis': active * (gravity[:, 0].square() + .04 * angular[:, 2].square()),
        'stand': stand * torch.exp(-((base_height - STAND_BASE_HEIGHT) / .09).square())
                 * (-gravity[:, 2]).clamp(0., 1.) * wheel_contact,
        'default_pose': stand * leg_error,
        'idle_default_pose': (~active) * leg_error,
        'settle_motion': stand * torch.log1p(
            linear.square().sum(1) / .10**2 + angular.square().sum(1) / .50**2
            + .10 * leg_speed_sq + .18 * wheel_speed_sq
        ),
        'effort': effort,
        'complete': completed.float(),
        'roll_angle_rad': term.best_rotation,
        'roll_passed_90': (term.best_rotation >= .5 * math.pi).float(),
        'roll_passed_180': (term.best_rotation >= math.pi).float(),
        'roll_passed_270': (term.best_rotation >= 1.5 * math.pi).float(),
        'roll_full_turn': term.turned.float(),
        'roll_completed': term.finished.float(),
        'idle_default_pose_error_rad': (~active) * leg_error.sqrt(),
    }
    env._dog27_side_roll_step = env.common_step_counter
    env._dog27_side_roll_terms = terms
    return terms


def roll_term(env, name, **geometry):
    return roll_terms(env, **geometry)[name]


def roll_out_of_bounds(env):
    xy = env.scene['robot'].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    return xy.abs().amax(1) > 2.5


def roll_failed(env):
    term = env.command_manager.get_term('side_roll')
    return (term.command[:, 0] > 0.) & (term.age >= ROLL_DEADLINE_S) & ~term.turned


def dog27_side_roll_env_cfg(play=False):
    cfg = dog27_flat_blind_env_cfg(play=play)
    if not play:
        cfg.episode_length_s = 16.
    cfg.curriculum = {}
    cfg.commands = {'side_roll': SideRollCommandCfg(resampling_time_range=(5., 7.), automatic=not play)}
    cfg.events['reset_base'].func = mdp.reset_root_state_uniform
    cfg.events['reset_base'].params = {'pose_range': {}}
    cfg.events.pop('push_robot', None)
    cfg.actions['joint_pos'] = RecoveryPositionActionCfg(
        entity_name='robot', actuator_names=DOG27_LEG_JOINT_NAMES, preserve_order=True,
        scale=1.20, target_speed=4.5, settle_s=0.,
    )
    # Allow planned side/back contact during the maneuver. Still terminate on
    # leaving the practice area and limit actuator targets and effort.
    cfg.terminations = {
        'time_out': TerminationTermCfg(func=mdp.time_out, time_out=True),
        'roll_failed': TerminationTermCfg(func=roll_failed),
        'left_area': TerminationTermCfg(func=roll_out_of_bounds),
    }
    for actuator, limit in zip(cfg.scene.entities['robot'].articulation.actuators, (14., 42., 8.), strict=True):
        actuator.effort_limit = actuator.saturation_effort = limit
    for group in cfg.observations.values():
        group.terms.pop('command')
        group.terms.pop('phase')
        group.terms['side_roll'] = ObservationTermCfg(
            func=mdp.generated_commands, params={'command_name': 'side_roll'},
        )
    geometry = {
        'legs': SceneEntityCfg('robot', joint_names=DOG27_LEG_JOINT_NAMES),
        'wheels': SceneEntityCfg('robot', joint_names=DOG27_WHEEL_JOINT_NAMES),
    }
    inherited = cfg.rewards
    cfg.rewards = {
        name: RewardTermCfg(func=roll_term, weight=weight, params={'name': name, **geometry})
        for name, weight in {
            'prepare_height': 1.5, 'roll_stage_error': -2., 'roll_progress': 5.,
            'roll_reversal': -2., 'pass_90': .6, 'pass_180': 1.2, 'pass_270': 1.2,
            'full_turn': 2.5,
            'off_axis': -1.5, 'stand': 3., 'default_pose': -12.,
            'idle_default_pose': -24.,
            'settle_motion': -.65, 'effort': -.45, 'complete': 125.,
        }.items()
    }
    cfg.rewards.update({k: inherited[k] for k in ('action_rate_l2', 'joint_pos_limits', 'is_terminated')})
    cfg.metrics = {
        name: MetricsTermCfg(func=roll_term, params={'name': name, **geometry}, reduce='max')
        for name in (
            'roll_angle_rad', 'roll_passed_90', 'roll_passed_180', 'roll_passed_270',
            'roll_full_turn', 'roll_completed',
        )
    }
    cfg.metrics['idle_default_pose_error_rad'] = MetricsTermCfg(
        func=roll_term, params={'name': 'idle_default_pose_error_rad', **geometry},
    )
    return cfg


def dog27_side_roll_runner_cfg():
    cfg = dog27_blind_ppo_runner_cfg()
    cfg.experiment_name = 'dog27_side_roll'
    cfg.actor.distribution_cfg['init_std'] = .35
    cfg.clip_actions = 1.
    return cfg
