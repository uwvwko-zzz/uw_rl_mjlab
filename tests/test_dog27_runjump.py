"""Standing-jump distance, first-touchdown and recovery contract regressions."""
import ast
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from src.assets.robots.dog27.jump import JumpMachine,JumpSettings,OBS_NAMES,CONTRACT,IDLE,REQUEST,FLIGHT,RECOVERY

SOURCE=Path('/home/uwvwko/桌面/Omni-Jump-wu/legged_gym/envs')


def sample(m,height=.477,contacts=(True,)*4,x=0.,y=0.,vz=0.,vx=0.,tilt=0.,rate=0.,wz=0.):
    m.advance(.02,m.array([[x,y,height]]*m.count),m.array([0.]*m.count),
              m.array([contacts]*m.count,dtype=m.boolean),vertical_velocity=m.array([vz]*m.count),
              tilt=m.array([tilt]*m.count),linear_velocity=m.array([[vx,0.,vz]]*m.count),
              roll_pitch_rate=m.array([rate]*m.count),yaw_rate=m.array([wz]*m.count))


def launch(m,distance=.2,origin_x=0.,origin_y=0.,yaw=0.):
    sample(m,x=origin_x,y=origin_y)
    assert m.trigger(.7,distance,yaw).all()
    sample(m,.6,(False,)*4,x=origin_x+.02,y=origin_y,vz=1.)
    sample(m,.7,(False,)*4,x=origin_x+.05,y=origin_y,vz=.2)
    assert m.events['liftoff'].all() and m.qualified_takeoff.all()



def test_all_kernel_formulas_and_weights_match_actual_tpin3_source():
    if not SOURCE.exists():pytest.skip('upstream checkout is only available on the development workstation')
    from src.tasks.jump.mdp import tpin3_kernels as port
    # Compare parsed function bodies to actual upstream, including inheritance.
    originals={};weights={}
    for folder,file,clsname,cfgfile,cfgname in [
        ('base','legged_robot.py','LeggedRobot','legged_robot_config.py','LeggedRobotCfg'),
        ('w1w','w1w.py','W1W','w1w_config_baseline.py','W1WCfg'),
        ('tpin3','tpin3.py','TPin3','tpin3_config.py','TPin3Cfg')]:
        tree=ast.parse((SOURCE/folder/file).read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==clsname)
        originals.update({n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)})
        cls=next(n for n in ast.parse((SOURCE/folder/cfgfile).read_text()).body if isinstance(n,ast.ClassDef) and n.name==cfgname)
        reward=next(n for n in cls.body if isinstance(n,ast.ClassDef) and n.name=='rewards')
        scales=next(n for n in reward.body if isinstance(n,ast.ClassDef) and n.name=='scales')
        for n in scales.body:
            if isinstance(n,ast.Assign):weights[n.targets[0].id]=ast.literal_eval(n.value)
    current=next(n for n in ast.parse(Path(port.__file__).read_text()).body if isinstance(n,ast.ClassDef))
    for n in current.body:
        if isinstance(n,ast.FunctionDef):
            source=originals[n.name]
            for f in (n,source):
                if isinstance(f.body[0],ast.Expr) and isinstance(f.body[0].value,ast.Constant) and isinstance(f.body[0].value.value,str):f.body=f.body[1:]
            assert ast.dump(n)==ast.dump(source),n.name
    assert {k:v for k,v in weights.items() if v}=={k:v for k,v in port.REWARD_WEIGHTS.items() if v}
    for name in port.REWARD_WEIGHTS:assert hasattr(port.TPin3RewardKernels,'_reward_'+name)


def test_zero_brake_overrides_delayed_target_and_preserves_moving_rows():
    from mjlab.actuator.actuator import ActuatorCmd
    from src.tasks.jump.mdp.control import BrakedWheelActuator
    a=BrakedWheelActuator.__new__(BrakedWheelActuator)
    a.stiffness=torch.zeros(2,4);a.damping=torch.full((2,4),2.)
    a.force_limit=torch.full((2,4),17.);a.saturation_effort=torch.full((2,4),17.)
    a.velocity_limit_motor=torch.full((2,4),42.9351)
    a.stop_mask=lambda:torch.tensor([True,False])
    z=torch.zeros(2,4);v=torch.ones(2,4)
    # Nonzero cmd is what remains AFTER the latency buffer.
    result=a.compute(ActuatorCmd(z,torch.full((2,4),3.),z,z,v))
    torch.testing.assert_close(result[0],torch.full((4,),-2.))
    torch.testing.assert_close(result[1],torch.full((4,),4.))


def test_registration_observations_controls_randomization_and_other_tasks_unchanged():
    import src.tasks
    from mjlab.tasks.registry import load_env_cfg
    c=load_env_cfg('Dog27-RunJump');play=load_env_cfg('Dog27-RunJump',play=True)
    assert tuple(c.observations['actor'].terms)==OBS_NAMES
    assert c.observations['actor'].history_length==5
    assert c.observations['actor'].terms['jump_height_command'].scale==2
    assert c.scene.terrain.terrain_type=='plane'
    assert c.observations['actor'].enable_corruption
    assert {'push_robot','foot_friction','encoder_bias','mass_inertia','base_com','motor_parameters','joint_friction'}<=c.events.keys()
    assert all(v.mode=='reset' for v in play.events.values())
    assert not play.observations['actor'].enable_corruption
    assert c.actions['joint_pos'].scale==.6
    for a in c.scene.entities['robot'].articulation.actuators:
        assert a.stiffness in (0.,80.) and a.damping==2. and a.delay_max_lag==4
    assert all(a.delay_max_lag==0 for a in play.scene.entities['robot'].articulation.actuators)
    old=load_env_cfg('Dog27-Rough-Blind');assert 'phase' not in old.observations['actor'].terms
    assert 'phase' not in old.observations['critic'].terms
    posture=load_env_cfg('Dog27-Flat-Posture');assert 'posture' in posture.observations['actor'].terms


def test_same_shape_old_checkpoint_is_rejected(tmp_path):
    from src.tasks.jump.runner import JumpRunner
    p=tmp_path/'v1.pt';torch.save({'infos':{'policy_contract':'dog27_runjump_v1'}},p)
    with pytest.raises(ValueError,match='matching 275 dimensions'):
        JumpRunner.__new__(JumpRunner).load(str(p))


def test_onnx_metadata_control_contract():
    import json
    from sim2sim.dog27.jump_player import validate_metadata
    from sim2sim.dog27.player import robot_profile
    p=robot_profile()
    meta={'policy_contract':CONTRACT,'observation_names':','.join(OBS_NAMES),
          'observation_terms_history_length':','.join(['5']*9),'observation_terms_scale':'1,1,1,1,1,1,1,2,1',
          'action_leg_names':','.join(p.action_leg_joints),'action_wheel_names':','.join(p.action_wheel_joints),
          'joint_names':','.join(p.leg_joints+p.wheel_joints),'default_joint_pos':','.join(map(str,[*p.default_q,0,0,0,0])),
          'wheel_action_scale':'30','leg_kp':'80','leg_kd':'2','wheel_damping':'2','distance_mode':'request_to_first_landing',
          'leg_action_scale':'.6','soft_joint_limit_factor':'.98','jump_settings':json.dumps(asdict(JumpSettings()))}
    assert validate_metadata(meta)==JumpSettings()
    meta['policy_contract']='dog27_runjump_v1'
    with pytest.raises(ValueError):validate_metadata(meta)


def test_flight_leg_height_spread_body_frame_and_contact_gates():
    from mjlab.utils.lab_api.math import quat_apply
    from src.tasks.jump.mdp.rewards import flight_leg_height_spread
    m=JumpMachine(1,'cpu');m.target_height[:]=.7
    m.mid_air[:]=True;m.settled_after_init[:]=True
    d=SimpleNamespace(body_link_pos_w=torch.zeros(1,4,3),root_link_pos_w=torch.zeros(1,3),
                      root_link_quat_w=torch.tensor([[1.,0.,0.,0.]]))
    robot=SimpleNamespace(data=d,find_bodies=lambda *a,**k:(list(range(4)),None))
    t=SimpleNamespace(machine=m,sync=lambda:None)
    env=SimpleNamespace(scene={'robot':robot},command_manager=SimpleNamespace(get_term=lambda _:t))
    body=torch.tensor([[[.28,-.17,-.4],[.28,.17,-.4],[-.28,-.17,-.4],[-.28,.17,-.4]]])
    d.body_link_pos_w=body.clone()
    assert flight_leg_height_spread(env)[0]==0
    d.body_link_pos_w[:,:,2]+=.2  # common tuck is not penalized
    assert flight_leg_height_spread(env)[0]==0
    d.body_link_pos_w[:,0:2,2]+=.2  # two high, two low
    torch.testing.assert_close(flight_leg_height_spread(env),torch.tensor([2.56]))
    # A rigid pitch rotation of the entire robot must not change leg asymmetry.
    angle=torch.tensor(.6)
    d.root_link_quat_w=torch.tensor([[torch.cos(angle/2),0.,torch.sin(angle/2),0.]])
    d.root_link_pos_w=torch.tensor([[2.,3.,1.]])
    d.body_link_pos_w=quat_apply(d.root_link_quat_w[:,None,:].expand(-1,4,-1),d.body_link_pos_w)+d.root_link_pos_w[:,None,:]
    torch.testing.assert_close(flight_leg_height_spread(env),torch.tensor([2.56]))
    m.mid_air[:]=False;assert flight_leg_height_spread(env)[0]==0
    m.mid_air[:]=True;m.settled_after_init[:]=False;assert flight_leg_height_spread(env)[0]==0
    m.settled_after_init[:]=True;m.target_height[:]=.477;assert flight_leg_height_spread(env)[0]==0
    # Pulse expiry does not disable this reward in flight / after a rebound.
    m.target_height[:]=.7;m.input_height[:]=.477;m.has_jumped[:]=True
    assert flight_leg_height_spread(env)[0]>0


@pytest.mark.parametrize('device',[None,'cpu'])
def test_distance_command_is_real_parameter_and_no_wheel_runup_command(device):
    m=JumpMachine(2,device);sample(m,x=3.,y=2.)
    assert m.trigger(.7,.36,0.).all()
    np.testing.assert_allclose(np.asarray(m.command[:,4]),.36)
    np.testing.assert_allclose(np.asarray(m.command[:,:3]),0.)
    assert m.wheel_brake.all()
    old=m.target_distance.copy() if device is None else m.target_distance.clone()
    assert not m.trigger(.75,.5,1.).any()
    np.testing.assert_allclose(np.asarray(m.target_distance),np.asarray(old))
    for _ in range(38):sample(m,x=3.)
    assert (m.input_height<m.settings.trigger_height).all()
    np.testing.assert_allclose(np.asarray(m.command[:,4]),.36)  # target persists after pulse
    for h,d in [(float('nan'),.1),(.7,-.1),(.7,1.21),(.5,0.)]:
        with pytest.raises(ValueError):m.trigger(h,d,0.)


@pytest.mark.parametrize('device',[None,'cpu'])
def test_request_origin_first_landing_freeze_then_buffered_success(device):
    m=JumpMachine(1,device);launch(m,.2,origin_x=2.)
    # Origin is request x=2, NOT the liftoff x=2.05.
    sample(m,.50,(True,)*4,x=2.2,vz=-.3)
    assert m.events['landing'][0] and not m.events['complete'][0]
    assert not m.events['success'][0] and m.landing_ok[0]
    assert float(m.distance[0])==pytest.approx(.2,abs=1e-6)
    assert m.command[0,0]==0 and m.input_height[0]<m.settings.trigger_height
    # Buffering motion does not alter distance or reset a stopping timer.
    events=0
    for _ in range(20):
        sample(m,x=2.5,vx=.3,vz=-.2,wz=.3)
        events+=int(m.events['success'][0])
    assert float(m.distance[0])==pytest.approx(.2,abs=1e-6)
    assert events==1 and m.successful[0] and not m.busy[0]
    assert m.wheel_brake[0]


@pytest.mark.parametrize('failure',['height','distance','lateral','tilt','rate','bounce'])
def test_success_requires_all_three_targets_and_no_bounce(failure):
    m=JumpMachine(1,'cpu')
    sample(m);m.trigger(.7,.2,0.)
    for _ in range(2):sample(m,.60 if failure=='height' else .70,(False,)*4,x=.05,vz=.2)
    sample(m,.50,x=.35 if failure=='distance' else .2,y=.1 if failure=='lateral' else 0.,
           tilt=.4 if failure=='tilt' else 0.,rate=2. if failure=='rate' else 0.,vz=-.3)
    if failure=='bounce':
        for _ in range(2):sample(m,.6,(False,)*4,x=.2)
    success_events=0
    for _ in range(25):
        sample(m,x=.2);success_events+=int(m.events['success'][0])
    assert success_events==0 and not m.successful[0]


def test_yaw_latches_distance_axis_and_recovery_accepts_new_move_command():
    m=JumpMachine(1)
    sample(m,x=1.,y=2.);assert m.trigger(.7,.2,np.pi/2)[0]
    for _ in range(2):sample(m,.7,(False,)*4,x=1.,y=2.1,vz=.2)
    sample(m,.5,x=1.,y=2.2,vz=-.3)
    assert float(m.distance[0])==pytest.approx(.2,abs=1e-6)
    assert abs(float(m.lateral[0]))<1e-6
    m.rolling[0]=[.4,0.,.2]
    np.testing.assert_allclose(m.command[0,:3],[.4,0.,.2])
    assert not m.wheel_brake[0]
    for _ in range(20):sample(m,x=1.2,y=2.2,vx=.4,wz=.2)
    assert m.successful[0]


def test_no_takeoff_times_out_and_partial_reset_is_scoped():
    m=JumpMachine(2,'cpu');sample(m);m.trigger(.7,.1,0.)
    for _ in range(205):sample(m)
    assert not m.busy.any() and not m.successful.any()
    sample(m);m.trigger(.7,.2,0.)
    saved=m.origin_xy[1].clone();m.reset(torch.tensor([0]))
    assert m.stage[0]==IDLE and m.stage[1]==REQUEST
    torch.testing.assert_close(m.origin_xy[1],saved)


def test_numpy_and_torch_distance_protocol_conformance():
    a,b=JumpMachine(2),JumpMachine(2,'cpu')
    for m in (a,b):launch(m,.2)
    for i in range(30):
        for m in (a,b):sample(m,.50 if i==0 else .477,x=.2,vz=-.3 if i==0 else 0.)
        for name in ('command','stage','distance','apex','landing_ok','successful','recovery_age'):
            np.testing.assert_allclose(np.asarray(getattr(a,name)),np.asarray(getattr(b,name)),atol=1e-6)


def test_gui_direct_distance_does_not_invent_velocity_or_accept_old_contract():
    from sim2sim.dog27.jump_player import request_distance_jump
    m=JumpMachine(1);sample(m)
    p=SimpleNamespace(machine=m,request_jump=lambda h,d:bool(m.trigger(h,d,0.)[0]))
    assert request_distance_jump(p,.7,.36,[0.,0.,0.])
    assert m.command[0,4]==pytest.approx(.36)
    np.testing.assert_allclose(m.rolling,0.)
    assert not request_distance_jump(p,.7,.1,[1.,0.,0.])
    np.testing.assert_allclose(m.rolling,0.)


def test_takeoff_delay_still_covers_one_to_four_grounded_wheels_only():
    from src.tasks.jump.mdp.rewards import takeoff_delay
    m=JumpMachine(1,'cpu');sample(m);m.trigger(.7,.2,0.)
    t=SimpleNamespace(machine=m,sync=lambda:None)
    env=SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _:t))
    for _ in range(15):sample(m);assert takeoff_delay(env)[0]==0
    for _ in range(2):sample(m,contacts=(True,False,False,False))
    assert takeoff_delay(env)[0]==1
    for _ in range(2):sample(m,.7,(False,)*4,vz=.2)
    assert takeoff_delay(env)[0]==0
    sample(m,.5,x=.2,vz=-.3);assert takeoff_delay(env)[0]==0


def test_initial_motion_does_not_invalidate_otherwise_valid_jump():
    m=JumpMachine(1,'cpu');sample(m)
    assert m.trigger(.7,.2,0.,start_velocity=torch.tensor([[.5,0.,0.]]))[0]
    for _ in range(2):sample(m,.7,(False,)*4,x=.05,vz=.2)
    sample(m,.5,x=.2,vz=-.3)
    for _ in range(20):sample(m,x=.2)
    assert m.successful[0] and m.landing_ok[0]
    assert float(m.start_speed[0])==pytest.approx(.5)


def test_height_and_distance_targets_only_complete_after_buffer_not_first_touch():
    from src.tasks.jump.mdp.rewards import jump_first_landing_distance,jump_success
    m=JumpMachine(1,'cpu');launch(m,.2)
    t=SimpleNamespace(machine=m,sync=lambda:None)
    env=SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _:t))
    sample(m,.5,x=.2,vz=-.3)
    torch.testing.assert_close(jump_first_landing_distance(env),torch.ones(1))
    assert jump_success(env)[0]==0
    sample(m,x=.5,vx=.5)
    assert jump_first_landing_distance(env)[0]==0
    assert m.distance[0]==pytest.approx(.2)
    successes=0
    for _ in range(15):
        sample(m,x=.5);successes+=int(jump_success(env)[0])
    assert successes==1 and m.successful[0]
    sample(m,x=.5);assert jump_success(env)[0]==0


def make_kernel_cache_term():
    from src.tasks.jump.mdp.commands import JumpCommand
    n=2;z=lambda *shape:torch.zeros(*shape)
    d=SimpleNamespace(root_link_lin_vel_b=z(n,3),root_link_lin_vel_w=z(n,3),
        root_link_ang_vel_b=z(n,3),projected_gravity_b=torch.tensor([[0.,0.,-1.]]*n),
        root_link_pos_w=z(n,3),root_link_quat_w=torch.tensor([[1.,0.,0.,0.]]*n),
        joint_pos=z(n,16),default_joint_pos=z(n,16),joint_vel=z(n,16),actuator_force=z(n,16))
    class Scene(dict):env_origins=z(n,3)
    env=SimpleNamespace(common_step_counter=3,num_envs=n,device='cpu',scene=Scene(
        robot=SimpleNamespace(data=d),jump_penalty_contact=SimpleNamespace(data=SimpleNamespace(force=z(n,12,3)))),
        action_manager=SimpleNamespace(action=z(n,16),prev_action=z(n,16)),
        termination_manager=SimpleNamespace(terminated=torch.zeros(n,dtype=torch.bool),time_outs=torch.zeros(n,dtype=torch.bool)))
    t=JumpCommand.__new__(JumpCommand);t._env=env;t._kernel_step=-1
    t.machine=JumpMachine(n,'cpu');t._leg_ids=list(range(12));t.wheel_ids=list(range(12,16))
    t._reward_joint_ids=t._leg_ids+t.wheel_ids
    t.manual=torch.zeros(n,dtype=torch.bool);t.pending=torch.zeros(n,dtype=torch.bool)
    t.total_requests=torch.zeros(());t.dt=.02
    return t,env,d


def test_reward_inputs_reused_within_batch_and_refreshed_next_step():
    t,env,d=make_kernel_cache_term()
    t.refresh_kernel();joint_snapshot=t.dof_pos;command_snapshot=t.commands
    for _ in range(28):
        t.refresh_kernel()
        assert t.dof_pos is joint_snapshot and t.commands is command_snapshot
    env.common_step_counter+=1;d.joint_pos[:,0]=.3
    t.refresh_kernel()
    assert t.dof_pos is not joint_snapshot
    torch.testing.assert_close(t.dof_pos[:,0],torch.full((2,),.3))


def test_reward_input_cache_invalidates_for_manual_commands_and_jump_requests():
    t,env,d=make_kernel_cache_term();t.refresh_kernel()
    previous=t.commands
    t.set_manual((.4,0.,0.));t.refresh_kernel()
    assert t.commands is not previous
    torch.testing.assert_close(t.commands[:,0],torch.full((2,),.4))
    previous=t.commands
    assert t.request_jump(.7,.2).all()
    t.refresh_kernel();assert t.commands is not previous
    torch.testing.assert_close(t.commands[:,4],torch.full((2,),.2))
    torch.testing.assert_close(t.commands[:,:3],torch.zeros(2,3))


def test_reward_input_cache_expires_after_reward_batch_and_partial_reset():
    t,env,d=make_kernel_cache_term();t.refresh_kernel();before=t.dof_pos
    t.sync=lambda:None;t._sync_step=3;t._cleanup_step=3
    t._update_metrics()  # Forward/command phase, same control-step counter.
    d.joint_pos[0,0]=.5;t.refresh_kernel()
    assert t.dof_pos is not before and t.dof_pos[0,0]==.5
    # Exercise real reset entry; stop just after invalidation to avoid mocking
    # unrelated reward/curriculum reset managers.
    before=t.dof_pos
    class StopReset(Exception):pass
    env.episode_length_buf=torch.zeros(2,dtype=torch.long)
    t._finish_window=lambda _:(_ for _ in ()).throw(StopReset())
    t.curriculum_totals=torch.zeros(5);t.episode_tracking_sum=torch.zeros(2);t.episode_tracking_steps=torch.ones(2)
    with pytest.raises(StopReset):t.reset(torch.tensor([0]))
    d.joint_pos[0,0]=0.;t.refresh_kernel()
    assert t.dof_pos is not before and t.dof_pos[0,0]==0.


@pytest.mark.parametrize('device',[None,'cpu'])
def test_impact_and_buffering_vertical_speed_are_not_hard_failure(device):
    m=JumpMachine(1,device);launch(m,.2)
    sample(m,.5,x=.2,vz=-1.4)
    assert m.touchdown_stable[0] and m.landing_ok[0]
    assert not m.events['success'][0]
    assert float(m.landing_vz[0])==pytest.approx(1.4)
    # Buffer motion is allowed; fixed elapsed time completes the attempt.
    successes=0
    for _ in range(20):
        sample(m,x=.2,vz=-.4,vx=.3,wz=.3)
        successes+=int(m.events['success'][0])
    assert m.successful[0] and not m.busy[0] and successes==1


def test_old_v3_onnx_impact_threshold_metadata_is_ignored():
    import json
    from sim2sim.dog27.jump_player import validate_metadata
    from sim2sim.dog27.player import robot_profile
    p=robot_profile();settings=asdict(JumpSettings())
    settings.update(max_height=.8,max_distance=.6,landing_vertical_speed_limit=.8,recovery_timeout=2.,recovery_tilt_limit=.15,
                    recovery_vertical_speed_limit=.15,stop_speed_limit=.08,stop_yaw_rate_limit=.15,start_speed_limit=.10)
    meta={'policy_contract':CONTRACT,'observation_names':','.join(OBS_NAMES),
          'observation_terms_history_length':','.join(['5']*9),'observation_terms_scale':'1,1,1,1,1,1,1,2,1',
          'action_leg_names':','.join(p.action_leg_joints),'action_wheel_names':','.join(p.action_wheel_joints),
          'joint_names':','.join(p.leg_joints+p.wheel_joints),'default_joint_pos':','.join(map(str,[*p.default_q,0,0,0,0])),
          'wheel_action_scale':'30','leg_kp':'80','leg_kd':'2','wheel_damping':'2',
          'distance_mode':'request_to_first_landing','leg_action_scale':'.6','soft_joint_limit_factor':'.98',
          'jump_settings':json.dumps(settings)}
    assert validate_metadata(meta)==JumpSettings()


def make_distance_reward_env():
    t,env,d=make_kernel_cache_term()
    t.sync=lambda:None
    env.command_manager=SimpleNamespace(get_term=lambda _:t)
    sample(t.machine);t.machine.trigger(.7,.15,0.)
    return t,env,d


def test_forward_launch_reward_covers_early_push_and_not_coupled_to_upward_speed():
    from src.tasks.jump.mdp.rewards import jump_launch_velocity,jump_flight_velocity
    t,env,d=make_distance_reward_env();m=t.machine
    d.root_link_lin_vel_w[:,0]=m.jump_velocity[:,0]
    d.root_link_lin_vel_w[:,2]=-.5  # crouching does not erase forward progress
    m.age[:]=.02
    torch.testing.assert_close(jump_launch_velocity(env),torch.ones(2))
    m.age[:]=.12
    torch.testing.assert_close(jump_launch_velocity(env),torch.ones(2))
    m.stage[:]=FLIGHT;m.mid_air[:]=True;m.first_flight[:]=True
    assert not jump_launch_velocity(env).any()
    torch.testing.assert_close(jump_flight_velocity(env),torch.ones(2))
    m.stage[:]=RECOVERY;m.first_flight[:]=False
    assert not jump_launch_velocity(env).any() and not jump_flight_velocity(env).any()
    m.stage[:]=REQUEST;m.mid_air[:]=False;m.target_distance[:]=0.
    assert not jump_launch_velocity(env).any()  # no stationary farming on vertical requests


def test_jump_velocity_score_distinguishes_half_speed_and_is_finite_for_vertical_jumps():
    from src.tasks.jump.mdp.rewards import jump_flight_velocity
    t,env,d=make_distance_reward_env();m=t.machine
    m.stage[:]=FLIGHT;m.first_flight[:]=True;m.mid_air[:]=True
    m.jump_velocity[:,0]=torch.tensor([.5,1.])
    d.root_link_lin_vel_w[:,0]=.5*m.jump_velocity[:,0]
    scores=jump_flight_velocity(env)
    torch.testing.assert_close(scores[0],scores[1])
    assert bool(((scores>.5)&(scores<.8)).all())
    d.root_link_lin_vel_w[:,0]=m.jump_velocity[:,0]
    torch.testing.assert_close(jump_flight_velocity(env),torch.ones(2))
    m.jump_velocity[:]=0.;d.root_link_lin_vel_w[:]=0.
    torch.testing.assert_close(jump_flight_velocity(env),torch.ones(2))
    d.root_link_lin_vel_w[:,1]=.2
    torch.testing.assert_close(jump_flight_velocity(env),torch.ones(2))  # lateral cost is separate


def test_first_landing_huber_error_stays_sensitive_to_large_misses_and_pays_once():
    from src.tasks.jump.mdp.rewards import jump_first_landing_distance_error
    m=JumpMachine(3,'cpu');m.target_distance[:]=.1;m.distance[:]=torch.tensor([.1,.2,.3])
    t=SimpleNamespace(machine=m,sync=lambda:None)
    env=SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _:t))
    m.events['landing'][:]=True
    torch.testing.assert_close(jump_first_landing_distance_error(env),torch.tensor([0.,.5,1.5]))
    m.distance[:]=torch.tensor([.4,.5,.6])
    values=jump_first_landing_distance_error(env)
    torch.testing.assert_close(values[1:]-values[:-1],torch.ones(2))
    m.target_distance[:]=0.;m.distance[:]=0.;m.lateral[:]=.05
    torch.testing.assert_close(jump_first_landing_distance_error(env),torch.full((3,),.5))
    m.events['landing'][:]=False;m.distance[:]=10.
    assert not jump_first_landing_distance_error(env).any()


def test_distance_reward_balance_has_explicit_weights_and_keeps_success_conditions():
    import src.tasks
    from mjlab.tasks.registry import load_env_cfg
    c=load_env_cfg('Dog27-RunJump')
    assert c.rewards['takeoff'].weight==2.
    assert c.rewards['jump_launch_velocity'].weight==12.
    assert c.rewards['jump_flight_velocity'].weight==6.
    assert c.rewards['jump_first_landing_distance'].weight==200.
    assert c.rewards['jump_first_landing_distance_error'].weight==-200.
    assert c.rewards['jump_success'].weight==200.
    assert c.commands['jump'].settings.distance_tolerance==.05
    assert c.actions['joint_pos'].scale==.6


def test_apex_score_uses_five_centimetre_scale_and_only_first_flight_or_landing():
    from src.tasks.jump.mdp.rewards import jump_apex_height
    t,env,d=make_distance_reward_env();m=t.machine
    m.target_height[:]=.7;m.apex[:]=torch.tensor([.7,.63])
    m.first_flight[:]=True
    values=jump_apex_height(env)
    torch.testing.assert_close(values,torch.tensor([1.,np.exp(-(.07/.05)**2)],dtype=torch.float32))
    m.first_flight[:]=False;m.events['landing'][:]=True
    torch.testing.assert_close(jump_apex_height(env),values)
    m.events['landing'][:]=False
    assert not jump_apex_height(env).any()  # no height farming in recovery/idle


def test_first_touchdown_height_error_is_symmetric_non_saturating_and_paid_once():
    from src.tasks.jump.mdp.rewards import jump_first_landing_height_error
    t,env,d=make_distance_reward_env();m=t.machine
    m.target_height[:]=.7;m.apex[:]=torch.tensor([.65,.75]);m.events['landing'][:]=True
    torch.testing.assert_close(jump_first_landing_height_error(env),torch.full((2,),.5))
    m.apex[:]=torch.tensor([.6,.8])
    torch.testing.assert_close(jump_first_landing_height_error(env),torch.full((2,),1.5))
    m.events['landing'][:]=False
    assert not jump_first_landing_height_error(env).any()


def test_liftoff_upward_velocity_uses_actual_height_and_does_not_constrain_crouch():
    from src.tasks.jump.mdp.rewards import jump_liftoff_vertical_velocity
    t,env,d=make_distance_reward_env();m=t.machine
    m.target_height[:]=.7;m.position[:,2]=torch.tensor([.6,.65])
    needed=torch.sqrt(2*9.81*(m.target_height-m.position[:,2]))
    d.root_link_lin_vel_w[:,2]=needed
    m.events['liftoff'][:]=True
    torch.testing.assert_close(jump_liftoff_vertical_velocity(env),torch.ones(2))
    d.root_link_lin_vel_w[:,2]=.75
    values=jump_liftoff_vertical_velocity(env)
    assert values[1]>values[0]  # less rise needed from a higher actual takeoff
    assert values[0]<.04
    m.events['liftoff'][:]=False;d.root_link_lin_vel_w[:,2]=-.5
    assert not jump_liftoff_vertical_velocity(env).any()
    m.events['liftoff'][:]=True
    assert not jump_liftoff_vertical_velocity(env).any()  # descending is not launch


def test_height_refinement_preserves_distance_rewards_controls_and_success_precision():
    import src.tasks
    from mjlab.tasks.registry import load_env_cfg
    c=load_env_cfg('Dog27-RunJump')
    assert len(c.rewards)==44
    assert c.rewards['task_max_height'].weight==4. and c.rewards['task_max_height'].params['scale']==.05
    assert c.rewards['jump_first_landing_height_error'].weight==-120.
    assert c.rewards['jump_liftoff_vertical_velocity'].weight==40.
    assert c.rewards['jump_height_progress'].weight==6.
    assert c.rewards['pre_takeoff_upward_velocity'].weight==6.
    assert c.rewards['jump_first_landing_distance'].weight==200.
    assert c.rewards['jump_first_landing_distance_error'].weight==-200.
    assert c.commands['jump'].settings.height_tolerance==.05
    assert c.commands['jump'].settings.distance_tolerance==.05
    assert c.actions['joint_pos'].scale==.6


@pytest.mark.parametrize('device',[None,'cpu'])
def test_buffer_elapsed_time_is_not_reset_by_normal_landing_motion(device):
    m=JumpMachine(1,device);launch(m,.2)
    sample(m,.5,x=.2,vz=-.3)
    for i in range(14):
        sample(m,.49,x=.3,contacts=(True,True,False,True),vx=.3,vz=.25,tilt=.2,wz=.4)
        assert not m.events['success'][0] and m.busy[0]
        assert float(m.recovery_age[0])==pytest.approx((i+1)*.02,abs=1e-6)
    sample(m,.49,x=.3,contacts=(True,True,False,True),vx=.3,vz=.25,tilt=.2,wz=.4)
    assert m.events['success'][0] and m.successful[0] and not m.busy[0]
    assert float(m.distance[0])==pytest.approx(.2)
    assert m.wheel_brake[0]  # zero-command braking remains active


def test_fall_during_landing_buffer_still_prevents_success():
    m=JumpMachine(1,'cpu');launch(m,.2)
    sample(m,.5,x=.2,vz=-.3);m.fail(torch.tensor([True]))
    for _ in range(20):
        sample(m,x=.2)
        assert not m.events['success'][0]
    assert not m.successful[0]


@pytest.mark.parametrize('device',[None,'cpu'])
def test_request_speed_is_recorded_but_does_not_gate_jump_success(device):
    m=JumpMachine(1,device);sample(m)
    assert m.trigger(.7,.2,0.,start_velocity=m.array([[.3,0.,0.]])).all()
    assert float(m.start_speed[0])==pytest.approx(.3)
    assert m.wheel_brake[0]
    assert not m.command[0,:3].any()
    sample(m,.6,(False,)*4,x=.02,vz=1.)
    sample(m,.7,(False,)*4,x=.05,vz=.2)
    sample(m,.5,x=.2,vz=-.3)
    assert m.landing_ok[0]
    successes=0
    for _ in range(15):
        sample(m,x=.2)
        successes+=int(m.events['success'][0])
    assert successes==1 and m.successful[0]
    assert float(m.start_speed[0])==pytest.approx(.3)
    assert float(m.distance[0])==pytest.approx(.2)
    assert m.wheel_brake[0]


def test_forward_learning_survives_lateral_push_and_has_continuous_progress():
    from src.tasks.jump.mdp.rewards import jump_launch_velocity,jump_lateral_velocity
    t,env,d=make_distance_reward_env();m=t.machine
    m.jump_velocity[:,0]=1.
    d.root_link_lin_vel_w[:,0]=torch.tensor([.2,.4])
    before=jump_launch_velocity(env).clone()
    assert 0<before[0]<before[1]<1
    d.root_link_lin_vel_w[:,1]=.45
    torch.testing.assert_close(jump_launch_velocity(env),before)
    assert bool((jump_lateral_velocity(env)>0).all())
    d.root_link_lin_vel_w[:,0]=0.
    assert not jump_launch_velocity(env).any()
    d.root_link_lin_vel_w[:,0]=-.2
    assert bool((jump_launch_velocity(env)<0).all())
    m.stage[:]=IDLE;m.first_flight[:]=False
    assert not jump_lateral_velocity(env).any()


def test_same_distance_miss_costs_the_same_at_short_and_long_targets():
    from src.tasks.jump.mdp.rewards import jump_first_landing_distance_error
    t,env,d=make_distance_reward_env();m=t.machine
    m.target_distance[:]=torch.tensor([.3,.6]);m.distance[:]=m.target_distance-.2
    m.events['landing'][:]=True
    torch.testing.assert_close(jump_first_landing_distance_error(env),torch.full((2,),1.5))


def test_timeout_before_landing_cannot_evade_distance_cost_or_double_charge():
    from src.tasks.jump.mdp.rewards import jump_first_landing_distance_error
    t,env,d=make_distance_reward_env();m=t.machine
    m.target_distance[:]=.4;m.distance[:]=.39  # unlanded travel earns no credit
    m.events['failure'][:]=True
    torch.testing.assert_close(jump_first_landing_distance_error(env),torch.full((2,),3.5))
    m.has_jumped[:]=True  # distance cost was already paid at first landing
    assert not jump_first_landing_distance_error(env).any()
    m.events['failure'][:]=False;m.has_jumped[:]=False
    assert not jump_first_landing_distance_error(env).any()


def test_first_landing_positive_reward_distinguishes_large_shortfalls():
    from src.tasks.jump.mdp.rewards import jump_first_landing_distance
    t,env,d=make_distance_reward_env();m=t.machine
    m.target_distance[:]=.4;m.distance[:]=torch.tensor([.175,.30]);m.events['landing'][:]=True
    values=jump_first_landing_distance(env)
    assert 0<values[0]<values[1]<1
    m.distance[:]=.4
    torch.testing.assert_close(jump_first_landing_distance(env),torch.ones(2))
    m.events['landing'][:]=False
    assert not jump_first_landing_distance(env).any()


@pytest.mark.parametrize('device',[None,'cpu'])
def test_one_metre_height_and_120cm_distance_are_valid_and_larger_targets_rejected(device):
    m=JumpMachine(1,device);sample(m)
    assert m.trigger(1.,1.2,0.).all()
    assert float(m.command[0,3])==pytest.approx(1.)
    assert float(m.command[0,4])==pytest.approx(1.2)
    m.reset(m.indices())
    with pytest.raises(ValueError):m.trigger(1.01,1.,0.)
    with pytest.raises(ValueError):m.trigger(1.,1.21,0.)


def test_extended_curriculum_preserves_old_levels_and_reaches_120cm():
    from src.tasks.jump.mdp.commands import LEVELS,HEIGHT_LEVELS
    assert LEVELS[:4]==(.15,.25,.40,.60)
    assert LEVELS==(.15,.25,.40,.60,.80,1.,1.2)
    assert HEIGHT_LEVELS[:4]==(.70,.78,.78,.78)
    assert HEIGHT_LEVELS==(.70,.78,.78,.78,.90,1.,1.)
    assert len(HEIGHT_LEVELS)==len(LEVELS)


def set_test_yaw(data,degrees):
    yaw=torch.deg2rad(torch.as_tensor(degrees,dtype=torch.float32))
    data.root_link_quat_w[:]=0.
    data.root_link_quat_w[:,0]=torch.cos(yaw/2)
    data.root_link_quat_w[:,3]=torch.sin(yaw/2)


def test_jump_heading_cost_is_relative_symmetric_and_wraps_at_pi():
    from src.tasks.jump.mdp.rewards import jump_heading_error
    t,env,d=make_distance_reward_env();m=t.machine
    m.heading[:]=torch.tensor([[0.,1.],[0.,1.]])
    set_test_yaw(d,[90.,90.])
    torch.testing.assert_close(jump_heading_error(env),torch.zeros(2),atol=1e-10,rtol=0.)
    set_test_yaw(d,[110.,70.])
    values=jump_heading_error(env)
    torch.testing.assert_close(values,torch.full((2,),1.5),atol=1e-5,rtol=1e-5)
    angle=torch.deg2rad(torch.tensor(179.));m.heading[:,0]=torch.cos(angle);m.heading[:,1]=torch.sin(angle)
    set_test_yaw(d,[-179.,177.])
    torch.testing.assert_close(jump_heading_error(env),torch.full((2,),.02),atol=1e-6,rtol=1e-5)


def test_jump_yaw_penalties_cover_flight_and_touchdown_but_allow_ordinary_turning():
    from src.tasks.jump.mdp.rewards import jump_heading_error,jump_yaw_rate
    t,env,d=make_distance_reward_env();m=t.machine
    set_test_yaw(d,[20.,-20.]);d.root_link_ang_vel_b[:,2]=torch.tensor([1.,-1.])
    for stage,flight,landing in [(REQUEST,False,False),(FLIGHT,True,False),(RECOVERY,False,True)]:
        m.stage[:]=stage;m.first_flight[:]=flight;m.events['landing'][:]=landing
        torch.testing.assert_close(jump_yaw_rate(env),torch.full((2,),1.5))
        assert bool((jump_heading_error(env)>0).all())
    for stage in (RECOVERY,IDLE):
        m.stage[:]=stage;m.first_flight[:]=False;m.events['landing'][:]=False;m.rolling[:,2]=.8
        assert not jump_yaw_rate(env).any() and not jump_heading_error(env).any()


def test_jump_yaw_costs_are_additive_and_leave_forward_tracking_reward_intact():
    import src.tasks
    from mjlab.tasks.registry import load_env_cfg
    from src.tasks.jump.mdp.rewards import jump_launch_velocity,jump_heading_error,jump_yaw_rate
    t,env,d=make_distance_reward_env();m=t.machine
    d.root_link_lin_vel_w[:,0]=m.jump_velocity[:,0]
    before=jump_launch_velocity(env).clone();set_test_yaw(d,[30.,-30.]);d.root_link_ang_vel_b[:,2]=2.
    assert jump_heading_error(env).sum()>0 and jump_yaw_rate(env).sum()>0
    torch.testing.assert_close(jump_launch_velocity(env),before)
    c=load_env_cfg('Dog27-RunJump')
    assert c.rewards['jump_heading_error'].weight==-4.
    assert c.rewards['jump_yaw_rate'].weight==-1.
    assert c.commands['jump'].settings.max_height==1.
    assert c.commands['jump'].settings.max_distance==1.2


def test_120cm_low_height_forward_reference_is_not_clipped():
    m=JumpMachine(1,'cpu');sample(m)
    assert m.trigger(.65,1.2,0.).all()
    duration=2*np.sqrt(2*(.65-m.settings.stand_height)/9.81)
    assert float(m.jump_velocity[0,0])==pytest.approx(1.2/duration,rel=1e-6)
