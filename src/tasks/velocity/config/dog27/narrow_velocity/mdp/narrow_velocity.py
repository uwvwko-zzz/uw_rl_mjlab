"""Narrow-stance velocity control with wide steps, without a route objective."""
from dataclasses import dataclass
import mujoco
import numpy as np
import torch
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.envs.mdp.events import reset_root_state_uniform
from ...locomotion.mdp import wheel_geometry as shared
from ...locomotion.mdp.zero_command import zero_command_mask


@dataclass(kw_only=True)
class WideStepTerrainCfg(SubTerrainCfg):
    step: bool = True
    fixed_height: float | None = None

    def function(self, difficulty, spec, rng):
        body = spec.body('terrain')
        floor = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                              pos=(6.,6.,-.05), size=(6.,6.,.05))
        geoms = [TerrainGeometry(geom=floor)]
        if self.step:
            height = self.fixed_height if self.fixed_height is not None else .02+.08*difficulty
            platform = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=(6.,6.,height/2), size=(1.5,4.5,height/2))
            geoms.append(TerrainGeometry(geom=platform, color=(.08,.55,.12,1.)))
        return TerrainOutput(origin=np.array([6.,6.,0.]), geometries=geoms)


def step_mask(env):
    terrain = env.scene.terrain
    names = list(terrain.cfg.terrain_generator.sub_terrains)
    return terrain.terrain_types == names.index('wide_step')


def step_height(env):
    terrain = env.scene.terrain
    if terrain.cfg.terrain_generator.curriculum:
        height = .02*(terrain.terrain_levels.float()+1)
    else:
        height = torch.full((env.num_envs,), .1, device=env.device)
    return height*step_mask(env)


def width_value(env):
    return shared.wheel_geometry(env)[1]


def width_observation(env):
    return width_value(env)[:,None]


def width_cost(env):
    return ((width_value(env)-.37).clamp_min(0.)/.03).square()


def monitor_width(env):
    """Latch physics-substep violations (derived geometry has the simulator's FK lag)."""
    span = shared.wheel_geometry(env)[1]
    if not hasattr(env, '_narrow_width_violation'):
        env._narrow_width_violation = torch.zeros_like(span, dtype=torch.bool)
        env._narrow_width_peak = torch.zeros_like(span)
    env._narrow_width_violation |= span >= .4
    env._narrow_width_peak = torch.maximum(env._narrow_width_peak, span)
    return env._narrow_width_peak


def width_failure(env):
    failed = width_value(env) >= .4
    if hasattr(env, '_narrow_width_violation'):
        failed |= env._narrow_width_violation
    return failed


def map_boundary(env):
    pos = env.scene['robot'].data.root_link_pos_w-env.scene.env_origins
    return (pos[:,:2].abs() > 5.5).any(-1)


def reset_narrow(env, env_ids, pose_range, velocity_range):
    reset_root_state_uniform(env,env_ids,pose_range,velocity_range)
    ids = env_ids[step_mask(env)[env_ids]]
    if len(ids):
        # Either side of the platform, independent of subsequent velocity commands.
        pose = dict(pose_range)
        pose['x'] = (-2.6,-2.4)
        choose_left = torch.rand(len(ids),device=env.device)<.5
        left,right = ids[choose_left],ids[~choose_left]
        if len(left): reset_root_state_uniform(env,left,pose,velocity_range)
        pose['x'] = (2.4,2.6)
        if len(right): reset_root_state_uniform(env,right,pose,velocity_range)
    for name in ('_narrow_width_violation','_narrow_width_peak',
                 '_narrow_climbed','_narrow_attempted'):
        if hasattr(env,name): getattr(env,name)[env_ids]=False
    env._narrow_step_cache = None


def climb_state(env):
    if getattr(env,'_narrow_step_cache',None)==env.common_step_counter:
        return env._narrow_climbed
    if not hasattr(env,'_narrow_climbed'):
        env._narrow_climbed=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
        env._narrow_attempted=torch.zeros_like(env._narrow_climbed)
    pos,span,_,_,bottom=shared.wheel_geometry(env)
    height=step_height(env)
    contact=env.scene['wheel_ground_contact'].data.found.reshape(env.num_envs,4,-1).gt(0).any(-1)
    top=((pos[...,0].abs()<1.45) & (pos[...,1].abs()<4.45)
         & ((bottom-height[:,None]).abs()<(.5*height).clamp_max(.015)[:,None]) & contact)
    upright=env.scene['robot'].data.projected_gravity_b[:,2]<-.85
    valid=step_mask(env) & upright & ~width_failure(env)
    env._narrow_climbed |= top.all(1) & valid
    approaching=((pos[...,0].abs()<1.65) & (pos[...,1].abs()<4.45)).any(1)
    env._narrow_attempted |= approaching & step_mask(env)
    env._narrow_step_cache=env.common_step_counter
    return env._narrow_climbed


def climbed_metric(env):
    return climb_state(env).float()


def height_curriculum(env,env_ids):
    terrain=env.scene.terrain
    if not hasattr(env,'_narrow_wins'):
        env._narrow_wins=torch.zeros(env.num_envs,device=env.device,dtype=torch.long)
        env._narrow_losses=torch.zeros_like(env._narrow_wins)
    climb_state(env)
    mask=step_mask(env)
    ids=env_ids[(env.episode_length_buf[env_ids]>0) & mask[env_ids]
                & (env._narrow_attempted[env_ids] | env._narrow_climbed[env_ids])]
    if len(ids):
        success=env._narrow_climbed[ids]
        wins,losses=env._narrow_wins,env._narrow_losses
        wins[ids]=torch.where(success,wins[ids]+1,0)
        losses[ids]=torch.where(success,0,losses[ids]+1)
        up,down=wins[ids]>=2,losses[ids]>=3
        levels=(terrain.terrain_levels[ids]+up.long()-down.long()).clamp(0,4)
        terrain.terrain_levels[ids]=levels
        terrain.env_origins[ids]=terrain.terrain_origins[levels,terrain.terrain_types[ids]]
        wins[ids[up|down]]=0;losses[ids[up|down]]=0
        env.extras.setdefault('log',{})['Step/climb_rate_at_reset']=success.float().mean()
    count=mask.sum().clamp_min(1)
    return {'mean_height_m':step_height(env).sum()/count,
            'at_10cm_fraction':((terrain.terrain_levels==4)&mask).sum()/count}


def huber(error):
    a=error.abs()
    return torch.where(a<=1.,.5*a.square(),a-.5)


def velocity_error(env):
    cmd=env.command_manager.get_command('twist')
    velocity=env.scene['robot'].data.root_link_lin_vel_b
    return huber((velocity[:,:2]-cmd[:,:2])/.25).sum(-1)


def yaw_error(env):
    cmd=env.command_manager.get_command('twist')
    yaw=env.scene['robot'].data.root_link_ang_vel_b[:,2]
    return huber((yaw-cmd[:,2])/.35)


def tracking_metrics(env):
    cmd=env.command_manager.get_command('twist')
    robot=env.scene['robot']
    error=(robot.data.root_link_lin_vel_b[:,:2]-cmd[:,:2]).abs()
    log=env.extras.setdefault('log',{})
    for name,mask in (('forward',cmd[:,0]>.1),('backward',cmd[:,0]<-.1),
                      ('turn',cmd[:,2].abs()>.1),('zero',zero_command_mask(env))):
        count=mask.sum().clamp_min(1)
        log[f'Tracking/{name}_fraction']=mask.float().mean()
        log[f'Tracking/{name}_vx_mae_m_s']=(error[:,0]*mask).sum()/count
        log[f'Tracking/{name}_yaw_mae_rad_s']=((robot.data.root_link_ang_vel_b[:,2]-cmd[:,2]).abs()*mask).sum()/count
    # Keep a settled stop diagnostic separate from the command-change braking period.
    term=env.command_manager.get_term('twist')
    settled=zero_command_mask(env) & ((env.common_step_counter-term.sample_step)*env.step_dt>.5)
    if not hasattr(env,'_narrow_wheel_ids'):
        env._narrow_wheel_ids=robot.find_joints(('.*_foot_joint',))[0]
    wheel_rms=robot.data.joint_vel[:,env._narrow_wheel_ids].square().mean(-1)
    log['Still/settled_wheel_rms_rad_s']=((wheel_rms*settled).sum()/settled.sum().clamp_min(1)).sqrt()
    log['Still/settled_sample_fraction']=settled.float().mean()
    return error.mean(-1)


class NarrowVelocityCommand(UniformVelocityCommand):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.sample_step=torch.zeros(env.num_envs,device=env.device,dtype=torch.long)

    def _resample_command(self,env_ids):
        super()._resample_command(env_ids)
        n=len(env_ids)
        bucket=torch.rand(n,device=self.device)
        # 30% stop, 30% straight, 20% pure turn, 20% combined motion.
        self.is_standing_env[env_ids]=bucket<.3
        vx=torch.empty(n,device=self.device).uniform_(.15,.8)
        vx*=torch.where(torch.rand(n,device=self.device)<.5,-1.,1.)
        yaw=torch.empty(n,device=self.device).uniform_(.2,1.)
        yaw*=torch.where(torch.rand(n,device=self.device)<.5,-1.,1.)
        self.vel_command_b[env_ids,0]=torch.where((bucket>=.6)&(bucket<.8),0.,vx)
        self.vel_command_b[env_ids,1]=0.
        self.vel_command_b[env_ids,2]=torch.where(bucket<.6,0.,yaw)
        self.vel_command_b[env_ids[bucket<.3]]=0.
        self.sample_step[env_ids]=self._env.common_step_counter


@dataclass(kw_only=True)
class NarrowVelocityCommandCfg(UniformVelocityCommandCfg):
    def build(self,env):
        return NarrowVelocityCommand(self,env)
