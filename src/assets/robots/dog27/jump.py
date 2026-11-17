"""Standing height/distance jump protocol, shared by training and native MuJoCo.

Height is the only trigger. Distance is a latched parameter. Position and heading
are captured at the request, distance is frozen at FIRST touchdown, and success
requires accurate height/distance, a stable touchdown and no rebound/fall
during a fixed landing buffer. Buffering motion is not a success failure.
"""
from dataclasses import dataclass
import math
import numpy as np

CONTRACT = 'dog27_standing_jump_distance_v3'
OBS_NAMES = ('base_ang_vel', 'projected_gravity', 'command', 'joint_pos',
             'joint_vel', 'wheel_joint_vel', 'actions',
             'jump_height_command', 'jump_distance_command')
HISTORY, OBS_SIZE, ACTION_SIZE = 5, 275, 16
LEG_SCALE, WHEEL_SCALE, WHEEL_LIMIT, SOFT_LIMIT = .6, 30., 42.9351, .98
IDLE, REQUEST, FLIGHT, RECOVERY = 0, 1, 2, 3


@dataclass(frozen=True)
class JumpSettings:
    stand_height: float = .477
    trigger_height: float = .62
    max_height: float = 1.
    max_distance: float = 1.2
    pulse_seconds: float = .75
    ready_seconds: float = 0.
    settled_height: float = .58
    height_tolerance: float = .05
    distance_tolerance: float = .05
    lateral_tolerance: float = .05
    max_launch_speed: float = 4.
    landing_tilt_limit: float = .25
    landing_rate_limit: float = 1.5
    recovery_seconds: float = .3  # fixed observation buffer, not a stop timer
    attempt_timeout: float = 4.

    def __post_init__(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError('Jump settings must be finite')
        if not 0 < self.stand_height < self.trigger_height < self.max_height:
            raise ValueError('Invalid height limits')
        if min(v for k,v in vars(self).items() if k!='ready_seconds')<=0 or self.ready_seconds<0:
            raise ValueError('Jump limits and timing must be positive')
        if not self.recovery_seconds<self.attempt_timeout:
            raise ValueError('Invalid recovery/attempt timeouts')


class JumpMachine:
    def __init__(self,count,device=None,settings=None):
        self.count,self.device=count,device
        self.settings=settings or JumpSettings()
        if device is None:
            self.xp=np;self.float,self.integer,self.boolean=np.float32,np.int64,np.bool_
        else:
            import torch
            self.xp=torch;self.float,self.integer,self.boolean=torch.float32,torch.int64,torch.bool
        self.rolling=self.zeros((count,3))
        self.jump_velocity=self.zeros((count,3))
        self.position=self.zeros((count,3))
        self.origin_xy=self.zeros((count,2))
        self.liftoff_xy=self.zeros((count,2))
        self.heading=self.zeros((count,2))
        self.last_contacts=self.zeros((count,4),self.boolean)
        self.contact_filt=self.zeros((count,4),self.boolean)
        for name in ('has_jumped','was_in_flight','first_flight','first_landing_event',
                     'settled_after_init','mid_air','qualified_takeoff','landing_ok',
                     'touchdown_stable','bounced','successful'):
            setattr(self,name,self.zeros(count,self.boolean))
        for name in ('input_height','target_height','task_max_height','apex','distance',
                     'lateral','age','ready','target_distance','parameter_distance',
                     'recovery_age','landing_tilt','landing_rate','landing_vz','start_speed'):
            setattr(self,name,self.zeros(count))
        self.stage=self.zeros(count,self.integer)
        self.steps_left=self.zeros(count,self.integer)
        self.events={k:self.zeros(count,self.boolean) for k in ('liftoff','landing','complete','success','failure','bounce')}
        self.reset(self.indices())

    def zeros(self,shape,dtype=None):
        kw={'dtype':dtype or self.float}
        if self.device is not None:kw['device']=self.device
        return self.xp.zeros(shape,**kw)

    def array(self,value,dtype=None):
        if self.device is None:return np.asarray(value,dtype=dtype or self.float)
        return self.xp.as_tensor(value,dtype=dtype or self.float,device=self.device)

    def indices(self):
        return np.arange(self.count) if self.device is None else self.xp.arange(self.count,device=self.device)

    def clone(self,value):return value.copy() if self.device is None else value.clone()

    def reset(self,ids):
        for value in vars(self).values():
            if isinstance(getattr(value,'shape',None),tuple) and value.shape[:1]==(self.count,):value[ids]=0
        for value in self.events.values():value[ids]=False
        self.input_height[ids]=self.target_height[ids]=self.settings.stand_height
        self.task_max_height[ids]=self.apex[ids]=self.settings.stand_height
        self.position[ids,2]=self.settings.stand_height
        self.mid_air[ids]=True
        self.heading[ids,0]=1.

    def start_window(self,ids,velocity,height,position=None,yaw=None,dt=.02,distance=0.,start_velocity=None):
        self.rolling[ids]=self.array(velocity)
        self.input_height[ids]=self.target_height[ids]=self.array(height)
        self.target_distance[ids]=self.parameter_distance[ids]=self.array(distance)
        for name in ('has_jumped','was_in_flight','first_flight','first_landing_event',
                     'qualified_takeoff','landing_ok','touchdown_stable','bounced','successful'):
            getattr(self,name)[ids]=False
        for name in ('distance','lateral','age','recovery_age','landing_tilt','landing_rate','landing_vz','start_speed'):
            getattr(self,name)[ids]=0.
        if position is not None:self.position[ids]=position
        self.start_speed[ids]=0. if start_velocity is None else self.xp.sqrt((start_velocity[:,:2]**2).sum(axis=-1))
        self.origin_xy[ids]=self.position[ids,:2]
        self.task_max_height[ids]=self.apex[ids]=self.position[ids,2]
        if yaw is None:yaw=self.zeros(len(ids))
        self.heading[ids,0]=self.xp.cos(yaw);self.heading[ids,1]=self.xp.sin(yaw)
        jump=self.input_height[ids]>=self.settings.trigger_height
        self.steps_left[ids]=jump*max(1,int(round(self.settings.pulse_seconds/dt)))
        self.stage[ids]=self.xp.where(jump,REQUEST,IDLE)
        # Privileged shaping reference only; NEVER sent as a locomotion command.
        duration=2*self.xp.sqrt(2*self.xp.clip(self.target_height[ids]-self.settings.stand_height,.01,None)/9.81)
        self.jump_velocity[ids]=0.
        self.jump_velocity[ids,0]=self.xp.clip(self.target_distance[ids]/duration,0.,self.settings.max_launch_speed)

    @property
    def busy(self):return self.stage!=IDLE

    @property
    def zero_stance(self):
        moving=(self.rolling**2).sum(axis=-1)>.05**2
        return ~moving & (self.input_height<self.settings.trigger_height) & ~self.mid_air

    @property
    def wheel_brake(self):
        # At zero manual command, do not use wheel propulsion to run up or roll
        # after landing. Legs must generate the standing-jump launch impulse.
        return (((self.rolling**2).sum(axis=-1)<=.05**2)|(self.stage==REQUEST)) & ~self.mid_air

    @property
    def settled_zero(self):
        return self.zero_stance & (~self.has_jumped | self.contact_filt.all(axis=-1))

    def trigger(self,height,distance,yaw,ids=None,position=None,dt=.02,start_velocity=None):
        ids=self.indices() if ids is None else ids
        h,d,y=self.array(height),self.array(distance),self.array(yaw)
        if not all(bool(self.xp.isfinite(v).all()) for v in (h,d,y)):
            raise ValueError('Non-finite jump request')
        if bool(((h<self.settings.trigger_height)|(h>self.settings.max_height)).any()):
            raise ValueError('Jump height outside model limits')
        if bool(((d<0)|(d>self.settings.max_distance)).any()):
            raise ValueError('Jump distance outside model limits')
        accepted=~self.busy[ids]
        chosen=ids[accepted]
        hv=self.xp.broadcast_to(h,(len(ids),))[accepted]
        dv=self.xp.broadcast_to(d,(len(ids),))[accepted]
        yv=self.xp.broadcast_to(y,(len(ids),))[accepted]
        pos=self.clone(self.position[chosen]) if position is None else self.array(position)[accepted]
        velocity=None if start_velocity is None else self.array(start_velocity)[accepted]
        self.start_window(chosen,self.clone(self.rolling[chosen]),hv,position=pos,yaw=yv,dt=dt,distance=dv,start_velocity=velocity)
        return accepted

    def after_reward(self):
        # Preserve peak/distance snapshots, but do not farm apex reward during
        # recovery or idle after the first landing.
        self.was_in_flight[self.has_jumped & ~self.mid_air]=False

    def advance(self,dt,position,yaw,contacts,vertical_velocity=None,tilt=None,
                linear_velocity=None,roll_pitch_rate=None,yaw_rate=None):
        xp,s=self.xp,self.settings
        for value in self.events.values():value[:]=False
        before=self.clone(self.stage)
        active=before!=IDLE
        self.position[:]=position
        self.age[:]=xp.where(active,self.age+dt,0.)
        pulse=self.steps_left>0
        self.steps_left[pulse]-=1
        self.input_height[pulse&(self.steps_left==0)]=s.stand_height
        self.contact_filt[:]=contacts|self.last_contacts
        self.mid_air[:]=~self.contact_filt.any(axis=-1)
        self.settled_after_init[self.contact_filt.all(axis=-1)&(position[:,2]<=s.settled_height)]=True
        vz=self.zeros(self.count) if vertical_velocity is None else vertical_velocity
        tilt=self.zeros(self.count) if tilt is None else tilt
        rate=self.zeros(self.count) if roll_pitch_rate is None else roll_pitch_rate
        liftoff=(before==REQUEST)&self.mid_air&self.settled_after_init
        self.was_in_flight[liftoff]=True
        self.liftoff_xy[liftoff]=position[liftoff,:2]
        self.stage[liftoff]=FLIGHT
        self.events['liftoff'][:]=liftoff
        upward=(self.stage==FLIGHT)&self.mid_air&(vz>.1)
        self.qualified_takeoff[upward]=True
        self.first_flight[:]=(self.stage==FLIGHT)&self.mid_air
        peak=active&~self.has_jumped
        self.apex[:]=xp.where(peak,xp.maximum(self.apex,position[:,2]),self.apex)
        self.task_max_height[:]=self.apex
        landing=(before==FLIGHT)&~self.mid_air
        self.first_landing_event[:]=landing
        self.has_jumped[landing]=True
        self.stage[landing]=RECOVERY
        self.steps_left[landing]=0
        self.input_height[landing]=s.stand_height
        delta=position[:,:2]-self.origin_xy
        self.distance[:]=xp.where(landing,(delta*self.heading).sum(axis=-1),self.distance)
        self.lateral[:]=xp.where(landing,delta[:,1]*self.heading[:,0]-delta[:,0]*self.heading[:,1],self.lateral)
        self.landing_tilt[:]=xp.where(landing,tilt,self.landing_tilt)
        self.landing_rate[:]=xp.where(landing,rate,self.landing_rate)
        self.landing_vz[:]=xp.where(landing,abs(vz),self.landing_vz)
        # Impact descent speed is shaped by rewards, not a hard failure.
        # Natural buffering motion is allowed during the fixed window below.
        stable_touch=(tilt<s.landing_tilt_limit)&(rate<s.landing_rate_limit)
        self.touchdown_stable[landing]=stable_touch[landing]
        accurate=(abs(self.apex-self.target_height)<=s.height_tolerance)&(abs(self.distance-self.target_distance)<=s.distance_tolerance)&(abs(self.lateral)<=s.lateral_tolerance)
        self.landing_ok[landing]=(accurate&stable_touch&self.qualified_takeoff)[landing]
        self.events['landing'][:]=landing
        recovering=before==RECOVERY
        bounce=recovering&self.mid_air
        self.events['bounce'][:]=bounce&~self.bounced
        self.bounced[bounce]=True
        self.recovery_age[:]=xp.where(recovering,self.recovery_age+dt,0.)
        # Allow ordinary impact absorption and exploratory motion. Do not
        # repeatedly restart a stop timer because one velocity sample is high.
        complete=recovering&(self.recovery_age+1e-6>=s.recovery_seconds)
        self.events['complete'][:]=complete
        self.events['success'][:]=complete&self.landing_ok&~self.bounced
        self.successful[self.events['success']]=True
        self.events['failure'][:]=complete&~self.events['success']
        self.stage[complete]=IDLE
        timeout=self.busy&(self.age>=s.attempt_timeout)
        self.fail(timeout)
        self.last_contacts[:]=contacts
        self.ready[:]=self.contact_filt.any(axis=-1)*dt

    def fail(self,mask):
        affected=mask&(self.busy|self.events['complete'])
        self.events['failure'][affected]=True
        self.events['success'][affected]=False
        self.events['complete'][affected]=False
        self.successful[affected]=False
        self.stage[affected]=IDLE
        self.steps_left[affected]=0
        self.input_height[affected]=self.settings.stand_height

    @property
    def command(self):
        result=self.zeros((self.count,5));result[:,:3]=self.rolling
        jumping=(self.stage==REQUEST)|(self.stage==FLIGHT)
        result[jumping,:3]=0.  # distance drives the leg impulse, not wheel run-up
        result[:,3]=self.input_height
        result[:,4]=self.xp.where(self.busy,self.target_distance,0.)
        return result
