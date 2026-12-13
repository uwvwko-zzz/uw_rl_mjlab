"""Single-command front-right wheel greeting on flat ground."""

from dataclasses import dataclass
from threading import Lock

import torch
from mjlab.envs import mdp
from mjlab.managers import (
    MetricsTermCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg,
)
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from src.assets.robots.dog27.dog27_constants import DOG27_LEG_JOINT_NAMES, DOG27_WHEEL_JOINT_NAMES
from src.assets.robots.dog27.posture import STAND_BASE_HEIGHT

from ..locomotion.env_cfgs import dog27_flat_blind_env_cfg
from ..locomotion.mdp.wheel_geometry import cylinder_extent
from ..recovery.recovery_env_cfg import RecoveryPositionActionCfg
from ..locomotion.rl_cfg import dog27_blind_ppo_runner_cfg

PREPARE_S = .35
LIFT_S = .55
WAVE_S = 1.60
LOWER_S = .55
DURATION_S = PREPARE_S + LIFT_S + WAVE_S + LOWER_S
WHEEL_ORDER = ('FR', 'FL', 'RL', 'RR')
LIFT_HEIGHT_M = .25
INITIAL_LIFT_HEIGHT_M = .12
VALID_WAVE_HEIGHT_M = .20
WAVE_REAR_X_M = .40
WAVE_TRAVEL_M = .065
MIN_WAVE_BASE_HEIGHT_M = .42
MIN_SURVIVING_BASE_HEIGHT_M = .34
# Policy steps, independent of the number of parallel environments.
CURRICULUM_RAMP_START = 300 * 24
CURRICULUM_RAMP_END = 2200 * 24


class GreetingCommand(CommandTerm):
    gui_title = 'Dog27 打招呼'
    gui_button = '打一次招呼'
    duration_s = DURATION_S

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._command = torch.zeros(self.num_envs, 2, device=self.device)
        self.start_step = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self.difficulty = torch.zeros(self.num_envs, device=self.device)
        self._request_lock = Lock()
        self._requested_env = None

    @property
    def command(self):
        return self._command

    @property
    def age(self):
        return self._command[:, 1] * self.duration_s

    def trigger(self, env_ids):
        idle = env_ids[self.start_step[env_ids] < 0]
        self.start_step[idle] = self._env.episode_length_buf[idle]
        progress = 1.
        if self.cfg.automatic:
            step = self._env.common_step_counter
            progress = max(0., min(1., (step - CURRICULUM_RAMP_START)
                                   / (CURRICULUM_RAMP_END - CURRICULUM_RAMP_START)))
        self.difficulty[idle] = progress

    def reset(self, env_ids):
        self.start_step[env_ids] = -1
        self._command[env_ids] = 0.
        with self._request_lock:
            if self._requested_env is not None and (env_ids == self._requested_env).any():
                self._requested_env = None
        return super().reset(env_ids)

    def _resample_command(self, env_ids):
        if self.cfg.automatic:
            first = self.command_counter[env_ids] == 0
            initial = env_ids[first]
            self.time_left[initial] = self.time_left[initial].uniform_(1., 3.)
            draw = torch.rand(len(env_ids), device=self.device)
            self.trigger(env_ids[~first & (draw < .80)])

    def _update_metrics(self):
        pass

    def _update_command(self, env_ids=None):
        if env_ids is None:
            with self._request_lock:
                requested, self._requested_env = self._requested_env, None
            if requested is not None:
                self.trigger(self.start_step.new_tensor([requested]))
        ids = slice(None) if env_ids is None else env_ids
        start = self.start_step[ids]
        elapsed = (self._env.episode_length_buf[ids] - start) * self._env.step_dt
        active = (start >= 0) & (elapsed < self.duration_s - 1e-6)
        self.start_step[ids] = torch.where(active, start, -1)
        self._command[ids, 0] = active.to(self._command.dtype)
        self._command[ids, 1] = torch.where(active, elapsed / self.duration_s, 0.)

    def create_gui(self, name, server, get_env_idx, **kwargs):
        with server.gui.add_folder(self.gui_title):
            button = server.gui.add_button(self.gui_button)

        @button.on_click
        def request(_event):
            with self._request_lock:
                self._requested_env = get_env_idx()


@dataclass(kw_only=True)
class GreetingCommandCfg(CommandTermCfg):
    automatic: bool = True

    def build(self, env):
        return GreetingCommand(self, env)


def smoothstep(value):
    t = value.clamp(0., 1.)
    return t.square() * (3. - 2. * t)


def base_height(env):
    return env.scene['robot'].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


def base_too_low(env):
    return base_height(env) < MIN_SURVIVING_BASE_HEIGHT_M


def greeting_rewards(env, *, legs, wheels, wheel_geoms, support_bodies):
    if getattr(env, '_dog27_greeting_step', -1) == env.common_step_counter:
        return env._dog27_greeting_terms

    entity = env.scene['robot']
    robot = entity.data
    command = env.command_manager.get_term('greeting')
    active = command.command[:, 0]
    age = command.age
    wave_time = (age - PREPARE_S - LIFT_S).clamp(0., WAVE_S)
    lift = smoothstep((age - PREPARE_S) / LIFT_S)
    lift *= smoothstep((DURATION_S - age) / LOWER_S)
    phase = 4. * torch.pi * wave_time / WAVE_S
    difficulty = command.difficulty
    nominal_height = INITIAL_LIFT_HEIGHT_M + (LIFT_HEIGHT_M - INITIAL_LIFT_HEIGHT_M) * difficulty
    travel = WAVE_TRAVEL_M * (.25 + .75 * difficulty)
    target_x = WAVE_REAR_X_M - .04 * (1. - difficulty) + travel * (.5 - .5 * phase.cos())
    waving = (age >= PREPARE_S + LIFT_S) & (age < PREPARE_S + LIFT_S + WAVE_S)

    angles = robot.joint_pos[:, legs.joint_ids] - robot.default_joint_pos[:, legs.joint_ids]
    support_error = angles[:, 3:].square().mean(1)
    geom_ids = entity.indexing.geom_ids[wheel_geoms.geom_ids]
    positions = robot.data.geom_xpos[:, geom_ids]
    axle_z = robot.data.geom_xmat[:, geom_ids].reshape(env.num_envs, 4, 3, 3)[..., 2, 2]
    bottom_z = positions[..., 2] - cylinder_extent(axle_z)
    height = (bottom_z[:, 0] - env.scene.env_origins[:, 2]).clamp_min(0.)
    sensor = env.scene['wheel_ground_contact']
    order = [sensor.primary_names.index(f'{leg}_foot') for leg in WHEEL_ORDER]
    contacts = (sensor.data.found.reshape(env.num_envs, 4, -1) > 0).any(2)[:, order].float()
    # The three support wheels are ordered counterclockwise on the floor.
    support = positions[:, 1:, :2]
    edge = support.roll(-1, dims=1) - support
    mass = robot.model.body_mass[:, robot.indexing.body_ids]
    com = (robot.body_com_pos_w * mass[..., None]).sum(1) / mass.sum(1, keepdim=True).clamp_min(1e-6)
    offset = com[:, None, :2] - support
    signed_distance = (
        (edge[..., 0] * offset[..., 1] - edge[..., 1] * offset[..., 0])
        / edge.norm(dim=-1).clamp_min(.05)
    )
    support_margin = signed_distance.amin(1)
    support_count = contacts[:, 1:].sum(1)
    supported = (support_count == 3.) & (contacts[:, 0] == 0.)
    target_height = nominal_height * lift
    lift_shortfall = (target_height - height).clamp_min(0.) / nominal_height
    lift_overshoot = (height - target_height).clamp(0., LIFT_HEIGHT_M) / nominal_height
    stage_clearance = VALID_WAVE_HEIGHT_M * nominal_height / LIFT_HEIGHT_M
    body_height = base_height(env)
    standing_gate = smoothstep((body_height - .38) / (MIN_WAVE_BASE_HEIGHT_M - .38))
    clearance_gate = supported * standing_gate * (height / stage_clearance).clamp(0., 1.)
    delta = positions[:, 0, :2] - robot.root_link_pos_w[:, :2]
    yaw = robot.heading_w
    front_x = delta[:, 0] * yaw.cos() + delta[:, 1] * yaw.sin()
    sweep_error = (front_x - target_x).abs()
    wave_tracking = waving * difficulty * clearance_gate * torch.exp(-(sweep_error / .022).square())
    standing = 1. - active
    wheel_speed_sq = robot.joint_vel[:, wheels.joint_ids].square()
    leg_speed_sq = robot.joint_vel[:, legs.joint_ids].square()
    angular_speed_sq = robot.root_link_ang_vel_w.square().sum(1)
    planar_speed_sq = robot.root_link_lin_vel_w[:, :2].square().sum(1)
    support_planar_speed_sq = robot.body_link_lin_vel_w[:, support_bodies.body_ids, :2].square().sum(2)
    # Ramp in near the end of lifting, when the support stance has been established.
    hold_still = smoothstep((lift - .75) / .25) * (.35 + .65 * difficulty)
    idle_body_error = planar_speed_sq / .06**2 + angular_speed_sq / .28**2
    idle_joint_error = leg_speed_sq.mean(1) / .70**2 + wheel_speed_sq.mean(1) / 1.5**2
    support_motion_error = (
        leg_speed_sq[:, 3:].mean(1) / .85**2
        + wheel_speed_sq[:, 1:].mean(1) / 1.5**2
        + support_planar_speed_sq.mean(1) / .08**2
    )
    gravity = robot.projected_gravity_b

    terms = {
        'wave_tracking': wave_tracking,
        'idle_pose': standing * angles.square().mean(1),
        'support_pose': (1. - .65 * active) * torch.exp(-support_error / .09),
        'upright': torch.exp(-((gravity[:, 2] + 1.) * 8.)),
        'base_height_error': (
            (body_height - (STAND_BASE_HEIGHT - .025 * active)) / .10
        ).square(),
        'base_collapse': ((MIN_WAVE_BASE_HEIGHT_M - body_height) / .08).clamp_min(0.).square(),
        'support_contact': (1. + 2. * lift) * (3. - support_count) / 3.,
        'lift_height_error': active * (lift_shortfall + .25 * lift_overshoot),
        'front_grounded': lift * contacts[:, 0],
        'wave_clearance': lift * clearance_gate,
        'support_margin': active * ((.045 - support_margin) / .12).clamp(0., 2.).square(),
        'still': planar_speed_sq + .12 * angular_speed_sq,
        'idle_body_motion': standing * torch.log1p(idle_body_error),
        'idle_joint_motion': standing * torch.log1p(idle_joint_error),
        'support_motion': hold_still * torch.log1p(support_motion_error),
        'hold_body_motion': hold_still * torch.log1p(
            planar_speed_sq / .10**2 + angular_speed_sq / .45**2
        ),
        'idle_grounded': standing * contacts.prod(1),
        'three_wheel_wave': (
            (lift > .95) & (height >= stage_clearance) & supported
            & (body_height >= MIN_WAVE_BASE_HEIGHT_M)
        ).float(),
        'front_clearance_m': active * height,
        'supported_clearance_m': active * supported * height,
        'wave_offset_error_m': waving * sweep_error,
        'wave_on_target': (waving & supported & (height >= stage_clearance)
                           & (body_height >= MIN_WAVE_BASE_HEIGHT_M)
                           & (sweep_error < .022)).float(),
        'base_height_drop_m': (STAND_BASE_HEIGHT - body_height).clamp_min(0.),
        'target_lift_height_m': active * nominal_height,
        'default_pose_error_rad': standing * angles.square().mean(1).sqrt(),
        'idle_base_speed_m_s': standing * planar_speed_sq.sqrt(),
        'idle_wheel_speed_rad_s': standing * wheel_speed_sq.mean(1).sqrt(),
        'wave_support_wheel_speed_rad_s': waving * wheel_speed_sq[:, 1:].mean(1).sqrt(),
        'wave_support_leg_speed_rad_s': waving * leg_speed_sq[:, 3:].mean(1).sqrt(),
    }
    env._dog27_greeting_step = env.common_step_counter
    env._dog27_greeting_terms = terms
    return terms


def greeting_term(env, name, **geometry):
    return greeting_rewards(env, **geometry)[name]


def dog27_greeting_env_cfg(play=False):
    cfg = dog27_flat_blind_env_cfg(play=play)
    if not play:
        cfg.episode_length_s = 18.
    cfg.curriculum = {}
    cfg.commands = {
        'greeting': GreetingCommandCfg(resampling_time_range=(5., 7.), automatic=not play),
    }
    cfg.events['reset_base'].func = mdp.reset_root_state_uniform
    cfg.events['reset_base'].params = {'pose_range': {}}
    cfg.events.pop('push_robot', None)
    cfg.actions['joint_pos'] = RecoveryPositionActionCfg(
        entity_name='robot', actuator_names=DOG27_LEG_JOINT_NAMES, preserve_order=True,
        scale={r'FR_calf_joint': 1.35, r'(?!FR_calf_joint$).*': .75},
        target_speed=4., settle_s=0.,
    )
    for group in cfg.observations.values():
        group.terms.pop('command')
        group.terms.pop('phase')
        group.terms['greeting'] = ObservationTermCfg(
            func=mdp.generated_commands, params={'command_name': 'greeting'},
        )
    geometry = {
        'legs': SceneEntityCfg('robot', joint_names=DOG27_LEG_JOINT_NAMES, preserve_order=True),
        'wheels': SceneEntityCfg(
            'robot', joint_names=DOG27_WHEEL_JOINT_NAMES, preserve_order=True,
        ),
        'wheel_geoms': SceneEntityCfg(
            'robot', geom_names=tuple(f'{leg}_wheel_collision' for leg in WHEEL_ORDER),
            preserve_order=True,
        ),
        'support_bodies': SceneEntityCfg(
            'robot', body_names=tuple(f'{leg}_foot' for leg in WHEEL_ORDER[1:]),
        ),
    }
    base_rewards = cfg.rewards
    cfg.rewards = {
        name: RewardTermCfg(func=greeting_term, weight=weight, params={'name': name, **geometry})
        for name, weight in {
            'wave_tracking': 6., 'idle_pose': -16., 'support_pose': 1.2, 'upright': 2.,
            'base_height_error': -2.5, 'base_collapse': -5.,
            'support_contact': -2., 'lift_height_error': -6., 'front_grounded': -2.,
            'wave_clearance': 3., 'support_margin': -2.,
            'still': -1.8, 'idle_body_motion': -.65, 'idle_joint_motion': -.55,
            'idle_grounded': 1.5, 'support_motion': -.9, 'hold_body_motion': -.8,
        }.items()
    }
    cfg.rewards.update({
        name: base_rewards[name]
        for name in ('action_rate_l2', 'joint_pos_limits', 'is_terminated')
    })
    cfg.terminations['base_too_low'] = TerminationTermCfg(func=base_too_low)
    cfg.metrics = {
        name: MetricsTermCfg(func=greeting_term, params={'name': name, **geometry})
        for name in (
            'three_wheel_wave', 'default_pose_error_rad', 'wave_on_target',
            'idle_base_speed_m_s', 'idle_wheel_speed_rad_s',
            'wave_support_wheel_speed_rad_s', 'wave_support_leg_speed_rad_s',
        )
    }
    cfg.metrics.update({
        name: MetricsTermCfg(func=greeting_term, params={'name': name, **geometry}, reduce='max')
        for name in (
            'front_clearance_m', 'supported_clearance_m', 'wave_offset_error_m',
            'target_lift_height_m', 'base_height_drop_m',
        )
    })
    return cfg


def dog27_greeting_runner_cfg():
    cfg = dog27_blind_ppo_runner_cfg()
    cfg.experiment_name = 'dog27_greeting'
    cfg.actor.distribution_cfg['init_std'] = .30
    cfg.clip_actions = 1.
    return cfg
