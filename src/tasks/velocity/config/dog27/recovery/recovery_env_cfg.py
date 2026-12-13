"""Dog27 self-righting on flat ground, 10 cm stairs and slopes."""
from dataclasses import dataclass
import math

import mujoco
import numpy as np
import torch
from mjlab.envs import mdp
from mjlab.managers import MetricsTermCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainGeneratorCfg, TerrainOutput
from mjlab.utils.lab_api.math import quat_from_angle_axis, quat_from_euler_xyz, quat_mul

from src.assets.robots.dog27.dog27_constants import DOG27_LEG_JOINT_NAMES

from ..locomotion.env_cfgs import dog27_rough_blind_env_cfg
from ..locomotion.rl_cfg import dog27_blind_ppo_runner_cfg

EFFORT_LIMITS = (12., 40., 3.)  # hip/calf, thigh, wheel (Nm)
TARGET_SPEED = 2.5  # rad/s
STAIR_RISE = .10
SETTLE_S = .30


@dataclass(kw_only=True)
class RecoveryPositionActionCfg(mdp.JointPositionActionCfg):
    target_speed: float = TARGET_SPEED
    settle_s: float = SETTLE_S

    def build(self, env):
        return RecoveryPositionAction(self, env)


class RecoveryPositionAction(mdp.JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._safe_target = torch.zeros_like(self._raw_actions)
        self.target_velocity = torch.zeros_like(self._safe_target)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._safe_target[env_ids] = self._offset[env_ids]
        self.target_velocity[env_ids] = 0.

    def target_speed_limit(self):
        return self.cfg.target_speed

    def process_actions(self, actions):
        super().process_actions(actions.clamp(-1., 1.))
        measured = self._entity.data.joint_pos[:, self.target_ids]
        limits = self._entity.data.soft_joint_pos_limits[:, self.target_ids]
        age = self._env.episode_length_buf[:, None]
        previous = torch.where(age == 0, measured, self._safe_target)
        goal = self._processed_actions.clamp(limits[..., 0], limits[..., 1])
        goal = torch.where(age * self._env.step_dt < self.cfg.settle_s, measured, goal)
        delta = self.target_speed_limit() * self._env.step_dt
        change = (goal - previous).clamp(-delta, delta)
        self._safe_target[:] = previous + change
        self.target_velocity[:] = change / self._env.step_dt
        self._processed_actions = self._safe_target


@dataclass(kw_only=True)
class RecoveryTerrainCfg(SubTerrainCfg):
    kind: str

    def function(self, difficulty, spec, rng):
        body = spec.body('terrain')
        geoms = []

        def box(pos, size, *, pitch=0.):
            geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size,
                                 quat=[math.cos(pitch/2), 0., math.sin(pitch/2), 0.])
            geoms.append(TerrainGeometry(geom=geom))

        surface = 0.
        if self.kind == 'stairs':
            box([4., 4., -.20], [4., 4., .20])
            for index in range(4):
                height = (index + 1) * STAIR_RISE
                box([3.25 + .5*index, 4., height/2], [.25, 3., height/2])
            surface = 2 * STAIR_RISE  # At the edge between the middle two steps.
        elif self.kind == 'slope':
            angle = math.radians(8. + 12.*difficulty)
            box([4., 4., -.20], [4., 4., .20])
            surface = 3.*math.sin(angle) + .10
            box([4., 4., surface - .10/math.cos(angle)], [3., 3., .10], pitch=-angle)
        else:
            box([4., 4., -.20], [4., 4., .20])
        return TerrainOutput(origin=np.array([4., 4., surface]), geometries=geoms)


def reset_fallen(env, env_ids):
    robot = env.scene['robot']
    state = robot.data.default_root_state[env_ids].clone()
    count = len(env_ids)
    # Sample all horizontal fall axes and reserve examples near full inversion.
    samples = torch.rand((count, 6), device=env.device)
    x, y, direction, heading, angle_sample, mixture = samples.unbind(1)
    upright = mixture < .07
    inverted = (mixture >= .07) & (mixture < .22)
    tilt = torch.lerp(torch.full_like(angle_sample, .5),
                      torch.full_like(angle_sample, math.cos(math.radians(165))), angle_sample).acos()
    tilt = torch.where(inverted, math.radians(165) + math.radians(15)*angle_sample, tilt)
    tilt = torch.where(upright, math.radians(10)*angle_sample, tilt)
    direction = direction * (2. * math.pi)
    zero = torch.zeros_like(direction)
    axis = torch.stack((direction.cos(), direction.sin(), zero), dim=1)
    yaw = quat_from_euler_xyz(zero, zero, math.pi*(2.*heading - 1.))
    state[:, :3] = env.scene.env_origins[env_ids]
    state[:, :2] += (2.*torch.stack((x, y), dim=1) - 1.) * .16
    state[:, 2] += torch.where(upright, .50, .42)
    state[:, 3:7] = quat_mul(yaw, quat_from_angle_axis(tilt, axis))
    state[:, 7:] = 0.
    robot.write_root_state_to_sim(state, env_ids=env_ids)


def applied_target(env):
    term = env.action_manager.get_term('joint_pos')
    return term._safe_target - term._offset


def upright_reward(env):
    return (1. - env.scene['robot'].data.projected_gravity_b[:, 2]) * .5


def standing_quality(env, asset_cfg):
    robot = env.scene[asset_cfg.name].data
    contact = env.scene['wheel_ground_contact'].data.found.reshape(env.num_envs, 4, -1)
    support = (contact > 0).any(-1).float().mean(-1)
    tilt = (-robot.projected_gravity_b[:, 2] - .82).clamp(0., .18) / .18
    error = (robot.joint_pos[:, asset_cfg.joint_ids] - robot.default_joint_pos[:, asset_cfg.joint_ids])
    return tilt * support * torch.exp(-4.*error.square().mean(1))


def recovered(env, asset_cfg):
    robot = env.scene[asset_cfg.name].data
    return (standing_quality(env, asset_cfg) > .50) & (
        robot.root_link_lin_vel_b.norm(dim=1) < .25) & (robot.root_link_ang_vel_b.norm(dim=1) < .7)


def standing_gate(env, asset_cfg):
    return ((standing_quality(env, asset_cfg) - .50) / .25).clamp(0., 1.)


def standing_spin_cost(env, asset_cfg):
    robot = env.scene[asset_cfg.name].data
    speed_sq = (robot.root_link_ang_vel_b / .50).square().sum(1)
    return standing_gate(env, asset_cfg) * (speed_sq / (1. + speed_sq))


def standing_drift_cost(env, asset_cfg):
    robot = env.scene[asset_cfg.name].data
    velocity = robot.root_link_lin_vel_w
    speed_sq = (velocity[:, :2] / .20).square().sum(1) + (velocity[:, 2] / .14).square()
    return standing_gate(env, asset_cfg) * (speed_sq / (1. + speed_sq))


def standing_target_rate_cost(env, asset_cfg):
    targets = env.action_manager.get_term('joint_pos').target_velocity
    target_cost = (targets / TARGET_SPEED).square().mean(1).clamp(0., 1.)
    return standing_gate(env, asset_cfg) * target_cost


def body_spin_cost(env):
    return env.scene['robot'].data.root_link_ang_vel_b.square().sum(1)


def effort_cost(env):
    return env.scene['robot'].data.actuator_force.square().mean(1) / EFFORT_LIMITS[1]**2


def left_area(env):
    position = env.scene['robot'].data.root_link_pos_w - env.scene.env_origins
    return (position[:, :2].abs().amax(1) > 2.5) | (position[:, 2] < -.6)


def dog27_recovery_env_cfg(play=False):
    cfg = dog27_rough_blind_env_cfg(play=play, include_phase=False)
    cfg.episode_length_s = 8.
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8., 8.), num_rows=3, num_cols=3, curriculum=True, color_scheme='none',
        sub_terrains={name: RecoveryTerrainCfg(proportion=1/3, kind=name)
                      for name in ('flat', 'stairs', 'slope')},
    )
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.curriculum = {}
    cfg.commands = {}
    legs = SceneEntityCfg('robot', joint_names=DOG27_LEG_JOINT_NAMES, preserve_order=True)
    cfg.actions = {'joint_pos': RecoveryPositionActionCfg(
        entity_name='robot', actuator_names=DOG27_LEG_JOINT_NAMES, preserve_order=True, scale=1.35)}
    for actuator, limit in zip(cfg.scene.entities['robot'].articulation.actuators, EFFORT_LIMITS):
        actuator.effort_limit = actuator.saturation_effort = limit
    cfg.scene.entities['robot'].articulation.actuators[-1].damping = .5
    cfg.events['reset_base'].func = reset_fallen
    cfg.events['reset_base'].params = {}
    cfg.events.pop('push_robot', None)
    for group in cfg.observations.values():
        group.terms.pop('command')
        group.terms['actions'] = ObservationTermCfg(func=applied_target)
    cfg.rewards = {
        'upright': RewardTermCfg(func=upright_reward, weight=1.2),
        'stand': RewardTermCfg(func=standing_quality, weight=3., params={'asset_cfg': legs}),
        'stable': RewardTermCfg(func=recovered, weight=1.5, params={'asset_cfg': legs}),
        'standing_spin': RewardTermCfg(func=standing_spin_cost, weight=-.40, params={'asset_cfg': legs}),
        'standing_drift': RewardTermCfg(func=standing_drift_cost, weight=-.35, params={'asset_cfg': legs}),
        'standing_target_rate': RewardTermCfg(func=standing_target_rate_cost, weight=-.25, params={'asset_cfg': legs}),
        'effort': RewardTermCfg(func=effort_cost, weight=-.6),
        'action_rate': RewardTermCfg(func=mdp.action_rate_l2, weight=-.06),
        'joint_limits': RewardTermCfg(func=mdp.joint_pos_limits, weight=-2., params={'asset_cfg': legs}),
        'body_spin': RewardTermCfg(func=body_spin_cost, weight=-.04),
    }
    cfg.metrics = {'recovered': MetricsTermCfg(func=recovered, reduce='last', params={'asset_cfg': legs})}
    cfg.terminations = {'time_out': TerminationTermCfg(func=mdp.time_out, time_out=True),
                        'left_area': TerminationTermCfg(func=left_area)}
    return cfg


def dog27_recovery_runner_cfg():
    cfg = dog27_blind_ppo_runner_cfg()
    cfg.experiment_name = 'dog27_recovery'
    cfg.clip_actions = 1.
    return cfg
