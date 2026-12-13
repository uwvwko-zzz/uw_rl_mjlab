"""TPin3 task port for Dog27; fixed actor observations and ordinary PPO."""
from dataclasses import replace,fields
from mjlab.envs import mdp
from mjlab.envs.mdp import dr
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch,ContactSensorCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction
from dataclasses import dataclass
from src.tasks.velocity.config.dog27.locomotion.env_cfgs import dog27_flat_blind_env_cfg
from src.assets.robots.dog27.jump import LEG_SCALE,WHEEL_SCALE,SOFT_LIMIT
from ...mdp.commands import JumpCommandCfg,velocity_command,height_command,distance_command
from ...mdp.rewards import reward,unsafe,privileged_jump,takeoff_delay,flight_leg_height_spread
from ...mdp.tpin3_kernels import REWARD_WEIGHTS
from ...mdp import rewards as jump_rewards
from ...mdp.control import BrakedWheelActuatorCfg,push_grounded


class JumpLegAction(JointPositionAction):
    def process_actions(self,actions):
        super().process_actions(actions)
        limits=self._entity.data.soft_joint_pos_limits[:,self._target_ids]
        self._processed_actions=self._processed_actions.clamp(min=limits[...,0],max=limits[...,1])


@dataclass(kw_only=True)
class JumpLegActionCfg(JointPositionActionCfg):
    def build(self,env):return JumpLegAction(self,env)


def dog27_runjump_env_cfg(play=False):
    cfg=dog27_flat_blind_env_cfg(play=play)
    cfg.episode_length_s=20. if not play else 1e9
    cfg.curriculum={};cfg.metrics={}
    robot=cfg.scene.entities['robot']
    robot.articulation.soft_joint_pos_limit_factor=SOFT_LIMIT
    actuators=[]
    for a in robot.articulation.actuators:
        iswheel=a.stiffness==0
        if iswheel:
            values={f.name:getattr(a,f.name) for f in fields(a) if f.init}
            a=BrakedWheelActuatorCfg(**values)
        actuators.append(replace(a,stiffness=0. if iswheel else 80.,damping=2.,
                                delay_min_lag=0,delay_max_lag=0 if play else 4,delay_update_period=4))
    robot.articulation.actuators=tuple(actuators)
    # Use plain root resets rather than RC27 lane reset.
    cfg.events['reset_base'].func=mdp.reset_root_state_uniform
    cfg.events['reset_base'].params['pose_range']={} if play else {'x':(-.5,.5),'y':(-.5,.5),'yaw':(-3.14,3.14)}
    cfg.events['reset_base'].params['velocity_range']={} if play else {axis:(-.5,.5) for axis in ('x','y','z','roll','pitch','yaw')}
    legs=SceneEntityCfg('robot',joint_names=('.*_(hip|thigh|calf)_joint',))
    wheels=SceneEntityCfg('robot',joint_names=('.*_foot_joint',))
    cfg.events['reset_robot_joints'].params.update(asset_cfg=legs,position_range=(0.,0.) if play else (-.05,.05),velocity_range=(0.,0.))
    cfg.events['reset_wheels']=EventTermCfg(func=mdp.reset_joints_by_offset,mode='reset',params={'asset_cfg':wheels,'position_range':(0.,0.),'velocity_range':(0.,0.)})
    if not play:
        cfg.events['base_com'].params['ranges']={0:(-.015,.015),1:(-.015,.015),2:(-.01,.01)}
        cfg.events['joint_friction']=EventTermCfg(func=dr.joint_friction,mode='startup',params={'asset_cfg':SceneEntityCfg('robot',joint_names=('.*',)),'ranges':(0.,.04),'operation':'abs'})
        cfg.events['push_robot']=EventTermCfg(func=push_grounded,mode='interval',interval_range_s=(8.,12.),params={'velocity_range':{'x':(-.5,.5),'y':(-.5,.5)}})
    else:
        cfg.events={k:v for k,v in cfg.events.items() if v.mode=='reset'}
    cfg.commands={'jump':JumpCommandCfg(resampling_time_range=(4.,4.),automatic=not play,curriculum=not play)}
    a=cfg.actions['joint_pos']
    cfg.actions['joint_pos']=JumpLegActionCfg(entity_name='robot',actuator_names=a.actuator_names,preserve_order=True,scale=LEG_SCALE,use_default_offset=True)
    cfg.actions['wheel_vel'].scale={r'(FR|RR)_foot_joint':WHEEL_SCALE,r'(FL|RL)_foot_joint':-WHEEL_SCALE}
    # User retains Dog27 control scales, soft target limits and wheel clipping.
    for group in ('actor','critic'):
        terms=cfg.observations[group].terms
        terms.pop('phase',None)
        terms['command']=ObservationTermCfg(func=velocity_command)
        terms['jump_height_command']=ObservationTermCfg(func=height_command,scale=2.)
        terms['jump_distance_command']=ObservationTermCfg(func=distance_command)
    cfg.observations['critic'].terms['jump_state']=ObservationTermCfg(func=privileged_jump)
    cfg.observations['actor'].enable_corruption=not play
    cfg.rewards={name:RewardTermCfg(func=reward,weight=weight,params={'kind':name}) for name,weight in REWARD_WEIGHTS.items() if weight}
    # Distance-conditioned standing jump replaces height-only success and the
    # old landing velocity target. Locomotion rewards remain available outside
    # REQUEST/FLIGHT and resume immediately at first touchdown.
    cfg.rewards.pop('jumping')
    cfg.rewards.pop('jump_landing_velocity')
    # Keep an exploration bridge, but do not pay a large return for a short hop.
    cfg.rewards['takeoff'].weight=2.
    cfg.rewards['jump_height_progress'].weight=6.
    cfg.rewards['pre_takeoff_upward_velocity'].weight=6.
    cfg.rewards['jump_flight_velocity']=RewardTermCfg(func=jump_rewards.jump_flight_velocity,weight=6.)
    for name,weight in {'jump_launch_velocity':12.,'jump_lateral_velocity':-2.,
        'jump_heading_error':-4.,'jump_yaw_rate':-1.,'jump_predicted_landing':6.,
        'jump_first_landing_distance':200.,'jump_first_landing_distance_error':-200.,'jump_success':200.,'jump_failure':-40.,
        'jump_ground_travel':-4.,'jump_recovery_stop':-4.}.items():
        cfg.rewards[name]=RewardTermCfg(func=getattr(jump_rewards,name),weight=weight)
    # Preserve accurate height learning with a smaller exploration budget.
    cfg.rewards['task_max_height']=RewardTermCfg(
        func=jump_rewards.jump_apex_height,weight=4.,params={'scale':.05})
    cfg.rewards['jump_first_landing_height_error']=RewardTermCfg(
        func=jump_rewards.jump_first_landing_height_error,weight=-120.,params={'scale':.05})
    cfg.rewards['jump_liftoff_vertical_velocity']=RewardTermCfg(
        func=jump_rewards.jump_liftoff_vertical_velocity,weight=40.,params={'scale':.35})
    cfg.rewards['takeoff_delay']=RewardTermCfg(
        func=takeoff_delay,weight=-10.,params={'grace_seconds':.3})
    cfg.rewards['flight_leg_height_spread']=RewardTermCfg(
        func=flight_leg_height_spread,weight=-2.,params={'tolerance':.04,'scale':.10})
    # Match TPin3 penalized and fatal bodies, adapted only by Dog27 link names.
    def sensor(name,bodies):
        return ContactSensorCfg(name=name,primary=ContactMatch(mode='body',pattern=bodies,entity='robot'),
            secondary=ContactMatch(mode='body',pattern='terrain'),fields=('found','force'),reduce='netforce',num_slots=1)
    cfg.scene.sensors=tuple(cfg.scene.sensors or ())+(
        sensor('jump_penalty_contact',tuple(f'{leg}_{part}' for leg in ('FR','FL','RR','RL') for part in ('hip','thigh','calf'))),
        sensor('jump_fatal_contact',('base_link',)+tuple(f'{leg}_{part}' for leg in ('FR','FL','RR','RL') for part in ('hip','thigh'))))
    from mjlab.tasks.velocity import mdp as velocity_mdp
    cfg.terminations={'time_out':TerminationTermCfg(func=mdp.time_out,time_out=True),
        'unsafe':TerminationTermCfg(func=unsafe),
        'illegal_contact':TerminationTermCfg(func=velocity_mdp.illegal_contact,params={'sensor_name':'jump_fatal_contact','force_threshold':1.})}
    cfg.sim.nconmax=256;cfg.sim.njmax=2048
    return cfg
