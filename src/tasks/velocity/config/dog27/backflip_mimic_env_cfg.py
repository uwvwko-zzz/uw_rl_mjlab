"""Track a retargeted Go2 backflip on a Dog27 with Go2W-style knee folding."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import mdp
from mjlab.managers import MetricsTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_error_magnitude

from src.assets.robots.dog27.dog27_constants import DOG27_LEG_JOINT_NAMES
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .backflip_env_cfg import backflip_robot_spec, dog27_backflip_env_cfg, dog27_backflip_runner_cfg
from .recovery_env_cfg import RecoveryPositionAction, RecoveryPositionActionCfg

MOTION_DIR = Path(__file__).resolve().parents[4] / 'assets' / 'robots' / 'dog27' / 'motions'
REFERENCE_FILE = MOTION_DIR / 'dog27_go2w_backflip.npz'
REFERENCE_RESET_FRACTION = .60
LANDING_HOLD_S = .60
PLAY_WAIT_S = .85
GO2_STAND = (.0, .8, -1.5)


def go2w_backflip_robot_spec():
    spec = backflip_robot_spec()
    for side in ('L', 'R'):
        for part in ('thigh', 'calf'):
            joint = spec.joint(f'R{side}_{part}_joint')
            # The corresponding front/rear pitch axes already agree per side.
            # Mirror the physical bend range so the rear knees can fold rearward.
            lo, hi = joint.range.copy()
            joint.range[:] = (-hi, -lo)
    return spec


@lru_cache(maxsize=1)
def go2_joint_signs():
    spec = go2w_backflip_robot_spec()
    return tuple(float(spec.joint(name).axis[0 if '_hip_' in name else 1])
                 for name in DOG27_LEG_JOINT_NAMES)


def go2w_backflip_default_angles():
    return dict(zip(DOG27_LEG_JOINT_NAMES, (q * sign for q, sign in zip(
        GO2_STAND * 4, go2_joint_signs(), strict=True,
    )), strict=True))


@lru_cache(maxsize=1)
def go2w_backflip_standing_height():
    model = go2w_backflip_robot_spec().compile()
    data = mujoco.MjData(model)
    for name, value in go2w_backflip_default_angles().items():
        data.joint(name).qpos[:] = value
    mujoco.mj_forward(model, data)
    return -.001 - min(wheel_bottom_heights(model, data))


def wheel_bottom_heights(model, data):
    values = []
    for leg in ('FL', 'FR', 'RL', 'RR'):
        geom = model.geom(f'{leg}_wheel_collision').id
        axis_z = abs(float(data.geom_xmat[geom, 8]))
        radius, half_width = model.geom_size[geom, :2]
        vertical_extent = radius * np.sqrt(max(0., 1. - axis_z**2)) + half_width * axis_z
        values.append(float(data.geom_xpos[geom, 2] - vertical_extent))
    return values


class BackflipReference:
    def __init__(self, env):
        with np.load(REFERENCE_FILE, allow_pickle=False) as clip:
            if tuple(clip['joint_names']) != DOG27_LEG_JOINT_NAMES or not np.isclose(float(clip['dt']), env.step_dt):
                raise ValueError('Dog27 backflip reference joint order or sampling period does not match')
            self.data = {
                key: torch.as_tensor(clip[key], dtype=torch.float32, device=env.device)
                for key in ('root_pos', 'root_quat', 'root_lin_vel', 'root_ang_vel',
                            'joint_pos', 'joint_vel', 'feet_b')
            }
        self.steps = len(self.data['root_pos'])
        if self.steps < 2 or any(len(x) != self.steps for x in self.data.values()):
            raise ValueError('Inconsistent Dog27 backflip reference length')
        robot = env.scene['robot']
        self.leg_ids, _ = robot.find_joints(DOG27_LEG_JOINT_NAMES, preserve_order=True)
        self.wheel_ids, _ = robot.find_bodies(
            ('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'), preserve_order=True,
        )
        moving = ((self.data['joint_vel'].abs().amax(1) > .1)
                  | (self.data['root_lin_vel'].norm(dim=1) > .05)
                  | (self.data['root_ang_vel'].norm(dim=1) > .1)).nonzero().flatten()
        if len(moving) < 2:
            raise ValueError('Dog27 backflip reference has no maneuver')
        self.first = max(0, int(moving[0]) - 1)
        self.last = min(self.steps - 1, int(moving[-1]) + 1)
        self.frame_offset = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.last_step = -1
        self.terms = {}
        self.seeded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.airborne = torch.zeros_like(self.seeded)
        self.touched_down = torch.zeros_like(self.seeded)
        self.touchdown_on_wheels = torch.zeros_like(self.seeded)
        self.completed = torch.zeros_like(self.seeded)
        self.success = torch.zeros_like(self.seeded)
        self.pitch = torch.zeros(env.num_envs, device=env.device)
        self.max_pitch = torch.zeros_like(self.pitch)
        self.air_time = torch.zeros_like(self.pitch)
        self.stable_time = torch.zeros_like(self.pitch)

    def clear(self, ids):
        for value in (self.seeded, self.airborne, self.touched_down, self.touchdown_on_wheels,
                      self.completed, self.success, self.pitch, self.max_pitch, self.air_time,
                      self.stable_time):
            value[ids] = 0


def reference(env):
    if not hasattr(env, '_dog27_backflip_reference_clip'):
        env._dog27_backflip_reference_clip = BackflipReference(env)
    return env._dog27_backflip_reference_clip


def reset_from_reference(env, env_ids, *, play):
    ref = reference(env)
    ref.clear(env_ids)
    wait = round(PLAY_WAIT_S / env.step_dt)
    ref.frame_offset[env_ids] = -wait if play else -torch.randint(
        wait + 1, (len(env_ids),), device=env.device,
    )
    mdp.reset_root_state_uniform(env, env_ids, pose_range={})
    if play:
        return
    ids = env_ids[torch.rand(len(env_ids), device=env.device) < REFERENCE_RESET_FRACTION]
    if len(ids) == 0:
        return
    frame = torch.randint(ref.first, ref.last + 1, (len(ids),), device=env.device)
    pose = ref.data['root_quat'][frame]
    root_state = torch.cat((
        ref.data['root_pos'][frame] + env.scene.env_origins[ids], pose,
        ref.data['root_lin_vel'][frame], quat_apply(pose, ref.data['root_ang_vel'][frame]),
    ), dim=1)
    robot = env.scene['robot']
    robot.write_root_state_to_sim(root_state, env_ids=ids)
    robot.write_joint_state_to_sim(
        ref.data['joint_pos'][frame], ref.data['joint_vel'][frame],
        joint_ids=ref.leg_ids, env_ids=ids,
    )
    ref.seeded[ids] = True
    ref.frame_offset[ids] = frame - ref.first


def reference_step(env):
    return env.episode_length_buf + reference(env).frame_offset


def reference_frame(env, lookahead=0):
    ref = reference(env)
    step = reference_step(env) + lookahead
    index = (step + ref.first).clamp(ref.first, ref.last)
    index = torch.where(step < 0, 0, index)
    return torch.where(step > ref.last - ref.first, ref.steps - 1, index)


def reference_command(env):
    ref = reference(env)
    index = reference_frame(env, lookahead=1)
    pose = ref.data['root_quat'][index]
    gravity = pose.new_tensor([0., 0., -1.]).expand(len(index), -1)
    phase = (index - ref.first).clamp(0, ref.last - ref.first) / (ref.last - ref.first)
    return torch.cat((
        phase[:, None],
        ref.data['joint_pos'][index],
        ref.data['joint_vel'][index] / 20.,
        quat_apply_inverse(pose, gravity),
        ref.data['root_pos'][index, 2:3],
        ref.data['root_ang_vel'][index] / 15.,
    ), dim=1)


class MimicPositionAction(RecoveryPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        names = [DOG27_LEG_JOINT_NAMES.index(name) for name in self.target_names]
        self.reference_targets = reference(env).data['joint_pos'][:, names]
        self.standing_target = self._offset.clone()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        ref = reference(self._env)
        frame = (ref.frame_offset[ids] + ref.first).clamp(0, ref.last)
        self._offset[ids] = torch.where(
            ref.seeded[ids, None], self.reference_targets[frame], self.standing_target[ids],
        )
        super().reset(env_ids)

    def process_actions(self, actions):
        # The next reference pose is the feedforward target for this control step.
        self._offset[:] = self.reference_targets[reference_frame(self._env, lookahead=1)]
        super().process_actions(actions)


def applied_mimic_target(env):
    action = env.action_manager.get_term('joint_pos')
    return action._safe_target - action.standing_target


@dataclass(kw_only=True)
class MimicPositionActionCfg(RecoveryPositionActionCfg):
    def build(self, env):
        return MimicPositionAction(self, env)


def reference_finished(env):
    ref = reference(env)
    return reference_step(env) >= ref.last - ref.first + round(LANDING_HOLD_S / env.step_dt)


def reference_deviation(env):
    ref = reference(env)
    index = reference_frame(env)
    robot = env.scene['robot'].data
    height = robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    height_error = (height - ref.data['root_pos'][index, 2]).abs()
    attitude_error = quat_error_magnitude(robot.root_link_quat_w, ref.data['root_quat'][index])
    return (height_error > .25) | (attitude_error > 1.4)


def update_reference_rewards(env):
    ref = reference(env)
    if ref.last_step == env.common_step_counter:
        return ref.terms
    ref.last_step = env.common_step_counter
    index = reference_frame(env)
    target = {name: value[index] for name, value in ref.data.items()}
    robot = env.scene['robot'].data
    root_pos = robot.root_link_pos_w - env.scene.env_origins
    root_quat = robot.root_link_quat_w
    # Wheel-center positions in the robot frame are regenerated for Dog27.
    feet = quat_apply_inverse(root_quat[:, None].expand(-1, 4, -1),
                              robot.body_link_pos_w[:, ref.wheel_ids] - robot.root_link_pos_w[:, None])
    pose_error = (robot.joint_pos[:, ref.leg_ids] - target['joint_pos']).square().mean(1)
    speed_error = (robot.joint_vel[:, ref.leg_ids] - target['joint_vel']).square().mean(1)
    attitude_error = quat_error_magnitude(root_quat, target['root_quat'])
    position_error = (root_pos - target['root_pos']).square()
    angular_error = (robot.root_link_ang_vel_b - target['root_ang_vel']).square().sum(1)
    velocity_error = (robot.root_link_lin_vel_w - target['root_lin_vel']).square().sum(1)
    feet_error = (feet - target['feet_b']).square().sum(2).mean(1)

    # Outcome metrics only credit rollouts that began at the standing pose.
    active = (reference_step(env) >= 0) & ~ref.seeded
    wheels = (env.scene['wheel_ground_contact'].data.found > 0).reshape(
        env.num_envs, 4, -1,
    ).any(2)
    body_contact = (env.scene['flip_nonwheel_contact'].data.found > 0).flatten(1).any(1)
    grounded = wheels.any(1)
    departure = active & ~grounded & ~body_contact & (robot.root_link_lin_vel_w[:, 2] > .15)
    ref.airborne |= departure
    first_touch = ref.airborne & ~ref.touched_down & (grounded | body_contact)
    ref.touchdown_on_wheels |= first_touch & grounded & ~body_contact
    turning = active & ~ref.touched_down
    ref.pitch += turning * (-robot.root_link_ang_vel_b[:, 1]).clamp(-24., 24.) * env.step_dt
    ref.max_pitch[:] = torch.maximum(ref.max_pitch, ref.pitch)
    ref.touched_down |= first_touch
    ref.air_time += (ref.airborne & ~ref.touched_down) * env.step_dt
    ref.completed |= active & (ref.max_pitch >= 5.5) & (ref.air_time >= .10)
    stable = ref.completed & ref.touchdown_on_wheels & ~body_contact & (
        (wheels.sum(1) >= 3) & (robot.projected_gravity_b[:, 2] < -.9)
        & (robot.root_link_lin_vel_w.norm(dim=1) < .3)
        & (robot.root_link_ang_vel_b.norm(dim=1) < .8)
    )
    ref.stable_time[:] = torch.where(stable, ref.stable_time + env.step_dt, 0.)
    ref.success |= ref.stable_time >= .30 - 1e-6
    ref.terms = {
        'joint_pose': torch.exp(-pose_error / .20),
        'joint_velocity': torch.exp(-speed_error / 20.),
        'root_attitude': torch.exp(-attitude_error.square() / .55),
        'root_height': torch.exp(-position_error[:, 2] / .025),
        'root_horizontal_position': torch.exp(-position_error[:, :2].sum(1) / .16),
        'root_angular_velocity': torch.exp(-angular_error / 30.),
        'root_velocity': torch.exp(-velocity_error / 2.),
        'wheel_position': torch.exp(-feet_error / .035),
        'pose_error_rad': pose_error.sqrt(),
        'attitude_error_rad': attitude_error,
        'height_error_m': position_error[:, 2].sqrt(),
        'angular_velocity_error_rad_s': angular_error.sqrt(),
        'standing_start_flip_angle_rad': ref.max_pitch,
        'standing_start_flip_completed': ref.completed,
        'standing_start_flip_succeeded': ref.success,
        'reference_reset': ref.seeded,
    }
    return ref.terms


def mimic_term(env, name):
    return update_reference_rewards(env)[name]


def dog27_backflip_mimic_env_cfg(play=False):
    cfg = dog27_backflip_env_cfg(play=play, pitch14=True)
    robot = cfg.scene.entities['robot']
    robot.spec_fn = go2w_backflip_robot_spec
    robot.init_state.joint_pos.update(go2w_backflip_default_angles())
    robot.init_state.pos = (0., 0., go2w_backflip_standing_height())
    # Write the reference after the inherited joint reset.
    reset = cfg.events.pop('reset_base')
    reset.func = reset_from_reference
    reset.params = {'play': play}
    cfg.events['reset_base'] = reset
    action = cfg.actions['joint_pos']
    cfg.actions['joint_pos'] = MimicPositionActionCfg(
        entity_name=action.entity_name, actuator_names=action.actuator_names,
        preserve_order=action.preserve_order, scale=.50,
        target_speed=20., settle_s=0.,
    )
    for group in cfg.observations.values():
        group.terms['actions'] = ObservationTermCfg(func=applied_mimic_target)
        group.terms['flip_command'] = ObservationTermCfg(func=reference_command)
    inherited = cfg.rewards
    cfg.rewards = {
        name: RewardTermCfg(func=mimic_term, weight=weight, params={'name': name})
        for name, weight in {
            'joint_pose': 3., 'joint_velocity': .35, 'root_attitude': 3.,
            'root_height': 1.5, 'root_horizontal_position': .25,
            'root_velocity': 1., 'root_angular_velocity': 1.5, 'wheel_position': 1.2,
        }.items()
    }
    cfg.rewards.update({k: inherited[k] for k in ('action_rate', 'joint_limits', 'effort')})
    cfg.terminations['reference_finished'] = TerminationTermCfg(
        func=reference_finished, time_out=True,
    )
    cfg.terminations['reference_deviation'] = TerminationTermCfg(func=reference_deviation)
    cfg.metrics = {
        term: MetricsTermCfg(func=mimic_term, params={'name': term})
        for term in ('pose_error_rad', 'attitude_error_rad',
                     'height_error_m', 'angular_velocity_error_rad_s')
    }
    cfg.metrics.update({
        term: MetricsTermCfg(func=mimic_term, reduce='last', params={'name': term})
        for term in ('standing_start_flip_angle_rad', 'standing_start_flip_completed',
                     'standing_start_flip_succeeded', 'reference_reset')
    })
    return cfg


def dog27_backflip_mimic_runner_cfg():
    cfg = dog27_backflip_runner_cfg()
    cfg.experiment_name = 'dog27_go2w_mimic_backflip_tracking'
    return cfg


class Dog27MimicRunner(VelocityOnPolicyRunner):
    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        # The reset already staggers rollouts and keeps reference phase aligned
        # with the physical state. Random episode counters would break that pairing.
        super().learn(num_learning_iterations, init_at_random_ep_len=False)
