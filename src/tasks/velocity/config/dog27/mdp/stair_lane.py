"""Narrow, full-staircase training with a fixed forward command and lane metrics."""
from dataclasses import dataclass
import mujoco
import numpy as np
import torch
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.managers.scene_entity_config import SceneEntityCfg
from ...yqz_000.mdp.curriculums import terrain_levels_with_stair_success


@dataclass(kw_only=True)
class StairLaneCfg(SubTerrainCfg):
    fixed_height: float | None = None

    def function(self, difficulty, spec, rng):
        del rng
        height = self.fixed_height if self.fixed_height is not None else .05 + .15 * difficulty / .65
        body = spec.body('terrain')
        geoms = []
        def box(name, pos, size):
            # Generator assigns globally unique names across rows and columns.
            geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size)
            geoms.append(TerrainGeometry(geom=geom))
        # Coordinates are local to an 8 x 8 m patch. No guard walls.
        box('lane_floor', [4., 4., -.05], [4., 4., .05])
        for i in range(10):
            h = (i + 1) * height
            box(f'lane_step_{i}', [2.2 + (i + .5) * .3, 4., h / 2], [.15, .6, h / 2])
        box('lane_landing', [6.6, 4., 5 * height], [1.4, .6, 5 * height])
        return TerrainOutput(origin=np.array([1., 4., 0.]), geometries=geoms)


def lane_mask(env):
    terrain = env.scene.terrain
    if terrain is None or terrain.cfg.terrain_generator is None or not terrain.cfg.terrain_generator.curriculum:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    names = list(terrain.cfg.terrain_generator.sub_terrains)
    mask = torch.zeros_like(terrain.terrain_types, dtype=torch.bool)
    for name in ('stair_lane', 'stair_lane20'):
        if name in names:
            mask |= terrain.terrain_types == names.index(name)
    return mask


def lane_height(env):
    terrain = env.scene.terrain
    generator = terrain.cfg.terrain_generator
    names = list(generator.sub_terrains)
    height = .05 + .15 * terrain.terrain_levels.float() / max(generator.num_rows - 1, 1)
    if 'stair_lane20' in names:
        height = torch.where(terrain.terrain_types == names.index('stair_lane20'), .20, height)
    return height


def lane_top(env):
    robot = env.scene['robot']
    ids, _ = robot.find_bodies(('FR_foot', 'FL_foot', 'RR_foot', 'RL_foot'), preserve_order=True)
    pos = robot.data.body_link_pos_w[:, ids] - env.scene.env_origins[:, None, :]
    top = ((pos[:, :, 0] > 4.25).all(1) & (pos[:, :, 1].abs() < .55).all(1)
           & (pos[:, :, 2] - .097 > 10 * lane_height(env)[:, None] - .04).all(1)
           & (pos[:, :, 2] - .097 < 10 * lane_height(env)[:, None] + .08).all(1)
           & (-robot.data.projected_gravity_b[:, 2] > .8))
    return top & lane_mask(env)


class LaneCommand(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = env_ids[lane_mask(self._env)[env_ids]]
        self.vel_command_b[ids, 0] = torch.empty(len(ids), device=self.device).uniform_(.25, .55)
        self.vel_command_b[ids, 1:] = 0.
        self.is_standing_env[ids] = False
        self.is_world_env[ids] = False
        self.is_heading_env[ids] = False

    def _update_command(self, env_ids=None):
        super()._update_command(env_ids)
        if self._env.scene.terrain is not None and self._env.scene.terrain.cfg.terrain_generator is not None:
            self.vel_command_b[lane_top(self._env)] = 0.


@dataclass(kw_only=True)
class LaneCommandCfg(UniformVelocityCommandCfg):
    def build(self, env):
        return LaneCommand(self, env)


def reset_lane_root(env, env_ids, pose_range, velocity_range, asset_cfg=SceneEntityCfg('robot')):
    reset_root_state_uniform(env, env_ids, pose_range, velocity_range, asset_cfg)
    ids = env_ids[lane_mask(env)[env_ids]]
    if len(ids):
        reset_root_state_uniform(env, ids, {'x': (-.1, .1), 'y': (-.06, .06), 'yaw': (-.05, .05)}, {}, asset_cfg)


def lane_alignment(env):
    robot = env.scene['robot']
    lateral = robot.data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]
    yaw = robot.data.heading_w
    return (lateral.square() / .3**2 + 2 * (1 - torch.cos(yaw))) * lane_mask(env)


def lane_stall(env, command_name):
    command = env.command_manager.get_command(command_name)
    speed = command[:, 0]
    vx = env.scene['robot'].data.root_link_lin_vel_b[:, 0]
    cost = ((.5 * speed - vx) / (.5 * speed).clamp_min(.05)).clamp(0, 1)
    return cost * lane_mask(env) * (speed > .1) * (env.episode_length_buf * env.step_dt > .5)


def lane_metrics_reward(env):
    top = lane_top(env)
    mask = lane_mask(env)
    env.extras['log']['Metrics/lane_top_fraction'] = top.float().sum() / mask.sum().clamp_min(1)
    # Reward stable completion; zero command on top retains the standing reward.
    return top.float()


def lane_curriculum(env, env_ids, command_name, asset_cfg=SceneEntityCfg('robot')):
    mask = lane_mask(env)[env_ids]
    ordinary = env_ids[~mask]
    if len(ordinary):
        terrain_levels_with_stair_success(env, ordinary, command_name, asset_cfg)
    ids = env_ids[mask]
    if len(ids):
        success = lane_top(env)[ids]
        # Only all-wheel completion promotes; falling off or partial climbs don't.
        env.scene.terrain.update_env_origins(ids, success, ~success)
        env.extras['log']['Metrics/lane_completed_at_reset'] = success.float().mean()
    return env.scene.terrain.terrain_levels.float().mean()
