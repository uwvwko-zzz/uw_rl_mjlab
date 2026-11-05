"""Small flat-ground lateral extension of the validated stair task."""
from dataclasses import dataclass
import torch
from .stairs import StairVelocityCommand, StairVelocityCommandCfg, stair_contact_loss


def flat_mask(env):
    terrain=env.scene.terrain
    mask=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    if terrain is None or terrain.cfg.terrain_generator is None:
        return mask
    for index,name in enumerate(terrain.cfg.terrain_generator.sub_terrains):
        if name=='flat':
            mask=terrain.terrain_types==index
    return mask


class FlatLateralCommand(StairVelocityCommand):
    def _resample_command(self,env_ids):
        super()._resample_command(env_ids)
        if not self.cfg.stair_sampling:
            return
        eligible=flat_mask(self._env)[env_ids] & ~self.is_standing_env[env_ids]
        selected=eligible & (torch.rand(len(env_ids),device=self.device)<self.cfg.flat_lateral_fraction)
        ids=env_ids[selected]
        if not len(ids):return
        self.raw_command[ids]=0.
        magnitude=torch.empty(len(ids),device=self.device).uniform_(*self.cfg.flat_lateral_speed)
        sign=torch.where(torch.rand(len(ids),device=self.device)<.5,-1.,1.)
        self.raw_command[ids,1]=magnitude*sign
        self.vel_command_b[ids]=self.raw_command[ids]
        self.is_world_env[ids]=False
        self.is_forward_env[ids]=False
        # Retain the baseline command-resampling timer and all other samples.


@dataclass(kw_only=True)
class FlatLateralCommandCfg(StairVelocityCommandCfg):
    flat_lateral_fraction: float=.5
    # Retain low-speed requests and restore the medium-speed range in which
    # the original policy demonstrated lateral stepping. Other commands retain
    # their original ranges, sampling proportions and timers.
    flat_lateral_speed: tuple[float,float]=(.15,1.0)

    def build(self,env):return FlatLateralCommand(self,env)


def flat_lateral_tracking(env,command_name,progress_scale_floor=.3,
                          forward_scale=.3,yaw_scale=.5,
                          forward_tolerance=.05,yaw_tolerance=.1,
                          all_terrains=False,include_mixed=False):
    """Dense reduction in lateral error, minus forward drift and yaw costs.

    Stationary behavior earns zero. Partial progress is rewarded even far from
    a large target. Overshoot and wrong-direction motion reduce the reward.
    Baseline posture, parking and torque terms remain intact.
    """
    if min(progress_scale_floor,forward_scale,yaw_scale)<=0:
        raise ValueError('Tracking scales must be positive')
    c=env.command_manager.get_command(command_name)
    pure=(c[:,0].abs()<1e-6)&(c[:,2].abs()<1e-6)&(c[:,1].abs()>=.15)
    data=env.scene['robot'].data
    vy=data.root_link_lin_vel_b[:,1]
    scale=c[:,1].abs().clamp(min=progress_scale_floor)
    progress=(c[:,1].abs()-(vy-c[:,1]).abs())/scale
    drift=((data.root_link_lin_vel_b[:,0]-c[:,0]).abs()-forward_tolerance).clamp(min=0.)/forward_scale
    yaw=((data.root_link_ang_vel_b[:,2]-c[:,2]).abs()-yaw_tolerance).clamp(min=0.)/yaw_scale
    value=(progress-drift-yaw).clamp(min=-2.,max=1.)
    terrain_active=torch.ones_like(pure) if all_terrains else flat_mask(env)
    command_active=(c[:,1].abs()>=.15) if include_mixed else pure
    active=terrain_active&command_active&(data.projected_gravity_b[:,2]<-.85)
    reward=torch.where(active,value,torch.zeros_like(value))
    # Log only the actual eligible samples, avoiding averages over stair/parked
    # environments that can conceal a missing command or an ineffective reward.
    count=active.sum().clamp(min=1)
    log=env.extras.setdefault('log',{})
    log['Lateral/active_fraction']=active.float().mean()
    log['Lateral/tracking_error']=((vy-c[:,1]).abs()*active).sum()/count
    log['Lateral/signed_speed']=(vy*c[:,1].sign()*active).sum()/count
    log['Lateral/forward_drift']=(data.root_link_lin_vel_b[:,0].abs()*active).sum()/count
    log['Lateral/dense_reward']=reward.sum()/count
    return reward


class lateral_start_contact_loss(stair_contact_loss):
    """Discount one lifted wheel only for upright, supported flat side steps."""

    def __call__(self, env, sensor_name, wheel_body_names, command_name,
                 command_threshold=0.1, force_threshold=1.0, all_terrains=False, **kwargs):
        cost = super().__call__(
            env, sensor_name, wheel_body_names, command_name,
            command_threshold, force_threshold, **kwargs)
        c = env.command_manager.get_command(command_name)
        data = env.scene['robot'].data
        # Require current support too, not just the inherited one-frame filter.
        sensor = env.scene[sensor_name].data
        found = sensor.found.reshape(env.num_envs, self.num_primary, -1).any(-1)
        force = sensor.force.reshape(env.num_envs, self.num_primary, -1, 3)
        magnitude = torch.nan_to_num(force.norm(dim=-1), nan=0., posinf=0., neginf=0.).amax(-1)
        support = (found & (magnitude > force_threshold))[:, self.columns].sum(-1)
        pure = (c[:, 0].abs() < 1e-6) & (c[:, 2].abs() < 1e-6) & (c[:, 1].abs() >= .15)
        stable = (data.projected_gravity_b[:, 2] < -.95)
        stable &= data.root_link_ang_vel_b.norm(dim=-1) < .5
        stable &= data.root_link_lin_vel_b[:, 0].abs() < .1
        terrain_active = torch.ones_like(pure) if all_terrains else flat_mask(env)
        eligible = terrain_active & pure & stable & (support >= 3) & (cost == 1.)
        relief = eligible.float() * .75
        env.extras.setdefault('log', {})['Lateral/supported_lift_fraction'] = eligible.float().mean()
        return cost - relief
