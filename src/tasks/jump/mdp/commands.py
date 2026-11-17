"""Mixed basic locomotion and distance-conditioned standing jumps."""
from dataclasses import dataclass,field
from types import SimpleNamespace
import torch
from mjlab.managers.command_manager import CommandTerm,CommandTermCfg
from src.assets.robots.dog27.jump import JumpMachine,JumpSettings,REQUEST,FLIGHT
from .tpin3_kernels import TPin3RewardKernels,REWARD_PARAMETERS

# Jump-distance curriculum; ordinary locomotion always keeps its full range.
LEVELS=(.15,.25,.40,.60,.80,1.,1.2)
HEIGHT_LEVELS=(.70,.78,.78,.78,.90,1.,1.)


class JumpCommand(CommandTerm,TPin3RewardKernels):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.machine=JumpMachine(self.num_envs,self.device,cfg.settings)
        self.manual=torch.full((self.num_envs,),not cfg.automatic,device=self.device,dtype=torch.bool)
        self.pending=torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)
        self.pending_time=torch.zeros(self.num_envs,device=self.device)
        self.pending_height=torch.full_like(self.pending_time,.65)
        self.pending_distance=torch.zeros_like(self.pending_time)
        self.level=cfg.initial_level;self.passes=0
        self.curriculum_totals=torch.zeros(5,device=self.device)
        self.counts=torch.zeros(len(LEVELS),device=self.device)
        self.successes=torch.zeros_like(self.counts)
        for name in ('total_requests','total_liftoffs','total_successes','total_failures'):
            setattr(self,name,torch.zeros((),device=self.device))
        self.tracking_sum=torch.zeros(self.num_envs,device=self.device)
        self.tracking_steps=torch.zeros_like(self.tracking_sum)
        self.episode_tracking_sum=torch.zeros_like(self.tracking_sum)
        self.episode_tracking_steps=torch.zeros_like(self.tracking_sum)
        self.landing_quality=torch.zeros_like(self.tracking_sum)
        self._sync_step=-1;self._cleanup_step=-1
        self._kernel_step=-1
        self._gui=None;self._gui_request=False;self._last_gui_id=None
        robot=env.scene['robot']
        self._leg_ids=robot.find_joints([f'{l}_{p}_joint' for l in ('FR','FL','RR','RL') for p in ('hip','thigh','calf')],preserve_order=True)[0]
        self.wheel_ids=robot.find_joints([f'{l}_foot_joint' for l in ('FR','FL','RR','RL')],preserve_order=True)[0]
        self._reward_joint_ids=self._leg_ids+self.wheel_ids
        self.leg_indices=list(range(12));self.wheel_indices=list(range(12,16))
        parameters=dict(REWARD_PARAMETERS)
        parameters.update(base_height_target=cfg.settings.stand_height,wheel_radius=.097,
                          wheel_lateral_positions=[-.1697,.1697,-.1697,.1697],wheel_forward_signs=[1.,-1.,1.,-1.])
        self.reward_cfg=SimpleNamespace(rewards=SimpleNamespace(**parameters))
        self.wheel_forward_signs=torch.tensor(parameters['wheel_forward_signs'],device=self.device)
        self.wheel_lateral_positions=torch.tensor(parameters['wheel_lateral_positions'],device=self.device)
        self.last_dof_vel=torch.zeros(self.num_envs,16,device=self.device)
        self.dt=env.step_dt
        for actuator in robot.actuators:
            if hasattr(actuator,'stop_mask'):actuator.stop_mask=lambda:self.machine.wheel_brake

    @property
    def command(self):return self.machine.command

    def _finish_window(self,ids):
        m=self.machine
        valid=self.tracking_steps[ids]>0
        requested=(m.target_height[ids]>=m.settings.trigger_height)&valid
        self.total_failures+=(requested&~m.successful[ids]).sum()
        attempts=ids[requested&(m.target_distance[ids]>.01)]
        good=m.successful[attempts]
        self.counts[self.level]+=len(attempts);self.successes[self.level]+=good.sum()
        self.curriculum_totals[1]+=len(attempts)
        self.curriculum_totals[2]+=good.sum()
        self.curriculum_totals[3]+=m.touchdown_stable[attempts].float().sum()
        self.tracking_sum[ids]=0;self.tracking_steps[ids]=0;self.landing_quality[ids]=0
        c=self.curriculum_totals
        if self.cfg.curriculum and c[0]>=512 and c[1]>=512:
            passed=(c[4]/c[0]>=.65)&(c[2]/c[1]>=.60)&(c[3]/c[1]>=.60)
            self.passes=self.passes+1 if bool(passed) else 0
            if self.passes>=2 and self.level<len(LEVELS)-1:self.level+=1;self.passes=0
            self._env.extras.setdefault('log',{}).update({'Jump/curriculum_tracking':(c[4]/c[0]).clone(),
                'Jump/curriculum_success':(c[2]/c[1]).clone(),'Jump/curriculum_stable_touchdown':(c[3]/c[1]).clone()})
            c.zero_()

    def _resample_command(self,env_ids):
        ids=env_ids[~self.manual[env_ids]]
        blocked=self.machine.busy[ids]|self.pending[ids]
        self.time_left[ids[blocked]]=.1
        ids=ids[~blocked]
        if not len(ids):return
        self._finish_window(ids)
        n=len(ids);device=self.device
        vel=torch.zeros(n,3,device=device)
        vel[:,0].uniform_(-2.,2.);vel[:,2].uniform_(-.8,.8)
        jump=torch.rand(n,device=device)<self.cfg.jump_probability
        heights=torch.empty(n,device=device).uniform_(.47,.52)
        stop=(~jump)&(torch.rand(n,device=device)<self.cfg.zero_probability)
        vel[stop|jump]=0.;heights[stop|jump]=self.cfg.settings.stand_height
        robot=self._env.scene['robot'].data
        pos=robot.root_link_pos_w[ids]-self._env.scene.env_origins[ids]
        self.machine.start_window(ids,vel,heights,position=pos,dt=self.dt)
        self._invalidate_kernel()
        # Fixed stop preparation, not a learned contact-readiness gate. Every
        # requested jump is exposed after this delay, even for a poor policy.
        self.pending[ids]=jump;self.pending_time[ids]=0.
        self.pending_height[ids]=torch.empty(n,device=device).uniform_(.65,min(HEIGHT_LEVELS[self.level],self.cfg.settings.max_height))
        self.pending_distance[ids]=torch.empty(n,device=device).uniform_(.05,LEVELS[self.level])
        vertical=torch.rand(n,device=device)<.2
        self.pending_distance[ids[vertical]]=0.

    def set_manual(self,velocity=(0.,0.,0.),env_ids=None):
        ids=self.machine.indices() if env_ids is None else env_ids
        self.manual[ids]=True;self.pending[ids]=False
        # New user movement commands are remembered during flight and applied
        # on landing. No horizontal command is invented from the jump distance.
        self.machine.rolling[ids]=torch.as_tensor(velocity,device=self.device)
        self._invalidate_kernel()

    def request_jump(self,height,distance=0.,env_ids=None):
        ids=self.machine.indices() if env_ids is None else env_ids
        d=self._env.scene['robot'].data;q=d.root_link_quat_w[ids]
        yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2))
        pos=d.root_link_pos_w[ids]-self._env.scene.env_origins[ids]
        accepted=self.machine.trigger(height,distance,yaw,ids,position=pos,dt=self.dt,start_velocity=d.root_link_lin_vel_w[ids])
        self._invalidate_kernel()
        self.total_requests+=accepted.sum()
        return accepted

    def _invalidate_kernel(self):
        self._kernel_step=-1

    def refresh_kernel(self):
        # All reward terms in this batch see the same post-physics state.
        # Gather/copy shared tensors only once, rather than once per term.
        step=self._env.common_step_counter
        if self._kernel_step==step:return
        d=self._env.scene['robot'].data;m=self.machine
        self.commands=m.command
        self.base_lin_vel=d.root_link_lin_vel_b;self.base_ang_vel=d.root_link_ang_vel_b
        self.projected_gravity=d.projected_gravity_b
        self.root_states=d.root_link_pos_w-self._env.scene.env_origins
        joint_ids=self._reward_joint_ids
        self.dof_pos=d.joint_pos[:,joint_ids];self.default_dof_pos=d.default_joint_pos[:,joint_ids]
        self.dof_vel=d.joint_vel[:,joint_ids]
        self.actions=self._env.action_manager.action;self.last_actions=self._env.action_manager.prev_action
        self.torques=d.actuator_force
        force=self._env.scene['jump_penalty_contact'].data.force.reshape(self.num_envs,-1,3)
        self.contact_forces=force;self.penalised_contact_indices=list(range(force.shape[1]))
        self.reset_buf=self._env.termination_manager.terminated;self.time_out_buf=self._env.termination_manager.time_outs
        for name in ('has_jumped','was_in_flight','first_flight','first_landing_event','contact_filt','mid_air','task_max_height'):
            setattr(self,name,getattr(m,name))
        self.jump_velocity_command=m.jump_velocity;self.jump_height_command=m.target_height
        self._kernel_step=step

    def kernel_reward(self,name):
        self.sync();self.refresh_kernel()
        original=self.cfg;self.cfg=self.reward_cfg
        try:value=getattr(self,'_reward_'+name)()
        finally:self.cfg=original
        # Normal locomotion/stance objectives must not oppose the leg-generated
        # forward impulse, or force a low stance while still airborne.
        if name in ('tracking_lin_vel','tracking_ang_vel','stand_still','stance_height','base_height'):
            value=value*((self.machine.stage!=REQUEST)&(self.machine.stage!=FLIGHT))
        return value

    def sync(self):
        step=self._env.common_step_counter
        if step==self._sync_step or step==0:return
        self._sync_step=step
        env=self._env;d=env.scene['robot'].data;m=self.machine
        if hasattr(self,'_current_dof_vel'):self.last_dof_vel.copy_(self._current_dof_vel)
        self._current_dof_vel=d.joint_vel[:,self._reward_joint_ids].clone()
        forces=env.scene['wheel_ground_contact'].data.force.reshape(self.num_envs,4,-1,3).sum(dim=2)
        contact=-forces[:,:,2]>1.
        pos=d.root_link_pos_w-env.scene.env_origins
        m.advance(env.step_dt,pos,torch.zeros(self.num_envs,device=self.device),contact,
                  vertical_velocity=d.root_link_lin_vel_w[:,2],tilt=d.projected_gravity_b[:,:2].norm(dim=-1),
                  linear_velocity=d.root_link_lin_vel_w,roll_pitch_rate=d.root_link_ang_vel_b[:,:2].norm(dim=-1),
                  yaw_rate=d.root_link_ang_vel_b[:,2])
        illegal=env.scene['jump_fatal_contact'].data.force.reshape(self.num_envs,-1,3).norm(dim=-1).amax(dim=-1)>1.
        m.fail((pos[:,2]<.30)|(d.projected_gravity_b[:,:2].norm(dim=-1)>.70)|illegal)
        self.pending_time+=self.pending.float()*env.step_dt
        self.landing_quality[m.first_landing_event]=m.touchdown_stable[m.first_landing_event].float()
        self.total_liftoffs+=m.events['liftoff'].sum();self.total_successes+=m.events['success'].sum()
        ordinary=(m.stage!=REQUEST)&(m.stage!=FLIGHT)
        score=torch.exp(-(m.command[:,:2]-d.root_link_lin_vel_b[:,:2]).square().sum(-1)/.25)*ordinary
        self.tracking_sum+=score;self.tracking_steps+=ordinary.float()
        self.episode_tracking_sum+=score;self.episode_tracking_steps+=ordinary.float()
        snapshot={k:v.clone() for k,v in m.events.items()}
        for key in ('apex','distance','lateral','landing_ok','touchdown_stable','landing_tilt','landing_rate','landing_vz','successful','start_speed'):
            snapshot[key]=getattr(m,key).clone()
        snapshot['landing_velocity_quality']=self.landing_quality.clone()
        env.extras['jump_snapshot']=snapshot
        log=env.extras.setdefault('log',{})
        for name,value in [('requests',self.total_requests),('liftoffs',self.total_liftoffs),('successes',self.total_successes),('failed_attempts',self.total_failures)]:log['Jump/'+name]=value.clone()
        log['Jump/level']=float(self.level);log['Jump/max_distance']=LEVELS[self.level]
        log['Jump/max_height']=min(HEIGHT_LEVELS[self.level],self.cfg.settings.max_height)
        log['Jump/active_fraction']=m.busy.float().mean()
        active=m.busy.float();log['Jump/request_speed']=(m.start_speed*active).sum()/active.sum().clamp_min(1)
        log['Jump/success_per_request']=self.total_successes/self.total_requests.clamp_min(1)
        landing=m.events['landing'].float();den=landing.sum().clamp_min(1)
        log['Jump/first_landing_distance_error']=((m.distance-m.target_distance).abs()*landing).sum()/den
        log['Jump/first_landing_height_error']=((m.apex-m.target_height).abs()*landing).sum()/den
        stop=m.zero_stance;den=stop.sum().clamp_min(1)
        log['Still/linear_speed']=(d.root_link_lin_vel_b[:,:2].norm(dim=-1)*stop).sum()/den
        log['Still/wheel_rms']=(d.joint_vel[:,self.wheel_ids].square().mean(-1).sqrt()*stop).sum()/den
        log['Still/default_pose_rms']=((d.joint_pos[:,self._leg_ids]-d.default_joint_pos[:,self._leg_ids]).square().mean(-1).sqrt()*stop).sum()/den
        log['Still/mask_fraction']=stop.float().mean()

    def _update_metrics(self):
        # The reward batch has ended. forward()/autoreset may already have
        # changed derived state without incrementing the control-step counter.
        self._invalidate_kernel()
        self.sync()
        if self._cleanup_step!=self._sync_step:
            self.machine.after_reward();self._cleanup_step=self._sync_step

    def _update_command(self,env_ids=None):
        if self._gui is not None:
            i=self._gui['index']();ids=torch.tensor([i],device=self.device)
            if self._last_gui_id is not None and i!=self._last_gui_id:self.manual[self._last_gui_id]=not self.cfg.automatic
            self._last_gui_id=i
            self.set_manual(tuple(x.value for x in self._gui['velocity']),ids)
            if self._gui_request:
                self.request_jump(self._gui['height'].value,self._gui['distance'].value,ids);self._gui_request=False
        chosen=self.machine.indices()[self.pending&(self.pending_time>=self.cfg.stop_preparation_seconds)&~self.machine.busy]
        if env_ids is not None:chosen=chosen[torch.isin(chosen,env_ids)]
        if len(chosen):
            accepted=self.request_jump(self.pending_height[chosen],self.pending_distance[chosen],chosen)
            self.pending[chosen[accepted]]=False

    def reset(self,env_ids):
        self._invalidate_kernel()
        done=env_ids[self._env.episode_length_buf[env_ids]>0]
        self.curriculum_totals[0]+=len(done)
        self.curriculum_totals[4]+=(self.episode_tracking_sum[done]/self.episode_tracking_steps[done].clamp_min(1)).sum()
        self.episode_tracking_sum[env_ids]=0;self.episode_tracking_steps[env_ids]=0
        self._finish_window(env_ids)
        self.pending[env_ids]=False;self.pending_time[env_ids]=0.
        self.machine.reset(env_ids);self.last_dof_vel[env_ids]=0
        if hasattr(self,'_current_dof_vel'):self._current_dof_vel[env_ids]=0
        return super().reset(env_ids)

    def create_gui(self,name,server,get_env_idx,**kwargs):
        with server.gui.add_folder('Dog27 Standing Distance Jump'):
            sliders=[server.gui.add_slider(label,min=lo,max=hi,step=.05,initial_value=0.) for label,lo,hi in [('vx',-2.,2.),('vy',0.,.3),('yaw',-.8,.8)]]
            height=server.gui.add_slider('Apex height (m)',min=self.cfg.settings.trigger_height,max=self.cfg.settings.max_height,step=.01,initial_value=.70)
            distance=server.gui.add_slider('First landing distance (m)',min=0.,max=self.cfg.settings.max_distance,step=.01,initial_value=.15)
            button=server.gui.add_button('Jump once')
            @button.on_click
            def request(_):self._gui_request=True
            server.gui.add_markdown('Height triggers; distance is latched at request. No wheel run-up. Zero movement command remains zero after landing.')
        self._gui={'index':get_env_idx,'velocity':sliders,'height':height,'distance':distance}


@dataclass(kw_only=True)
class JumpCommandCfg(CommandTermCfg):
    settings:JumpSettings=field(default_factory=JumpSettings)
    automatic:bool=True
    jump_probability:float=.4
    zero_probability:float=.25
    curriculum:bool=True
    initial_level:int=0
    stop_preparation_seconds:float=.6
    def __post_init__(self):
        if not 0<=self.initial_level<len(LEVELS):raise ValueError('Invalid distance level')
        if self.stop_preparation_seconds<0:raise ValueError('Stop preparation time must be nonnegative')
    def build(self,env):return JumpCommand(self,env)


def term(env):
    t=env.command_manager.get_term('jump');t.sync();return t

def velocity_command(env):return env.command_manager.get_command('jump')[:,:3]
def height_command(env):return env.command_manager.get_command('jump')[:,3:4]
def distance_command(env):return env.command_manager.get_command('jump')[:,4:5]
