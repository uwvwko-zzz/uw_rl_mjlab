"""Physical width, exact obstacle geometry and bridge success anti-shortcut checks."""
from types import SimpleNamespace as NS
import mujoco
import numpy as np
import torch
import src.tasks
from mjlab.tasks.registry import load_env_cfg
from src.assets.robots.dog27.dog27_constants import get_spec, DOG27_LEG_JOINT_NAMES
from src.tasks.velocity.config.dog27.mdp import narrow_bridge as b


def test_blind_actor_and_commands_have_no_bridge_state():
    from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommandCfg
    ordinary=load_env_cfg('Dog27-Flat-Blind')
    for play in (False,True):
        cfg=load_env_cfg('Dog27-Narrow-Bridge',play=play)
        assert list(cfg.observations['actor'].terms)==[
            name for name in ordinary.observations['actor'].terms if name != 'phase']
        assert cfg.observations['actor'].history_length==5
        assert 'phase' not in cfg.observations['critic'].terms
        assert 'height_scan' not in cfg.observations['actor'].terms
        assert 'height_scan' in cfg.observations['critic'].terms
        scan=next(sensor for sensor in cfg.scene.sensors if sensor.name=='terrain_scan')
        assert scan.pattern.generate_rays(None,'cpu')[0].shape==(187,3)
        assert scan.include_geom_groups==(0,)
        assert 'bridge_relative' in cfg.observations['critic'].terms
        cmd=cfg.commands['twist']
        assert type(cmd) is b.BridgeManeuverCommandCfg
        assert b.BridgeManeuverCommand._update_command is b.UniformVelocityCommand._update_command
        assert not cmd.heading_command and cmd.rel_world_envs==0.
        assert cmd.ranges.lin_vel_y==(0.,0.) and cmd.ranges.ang_vel_z==(-.8,.8)


def test_exact_bridge_and_reference_tire_envelope():
    spec=mujoco.MjSpec(); spec.worldbody.add_body(name='terrain')
    out=b.NarrowBridgeTerrainCfg().function(1., spec, np.random.default_rng(1))
    np.testing.assert_allclose(out.geometries[1].geom.size, [1.5,.2,.05])
    np.testing.assert_allclose(out.geometries[1].geom.pos, [3.5,4.,.05])
    np.testing.assert_allclose(out.origin, [1.,4.,0.])
    cfg=load_env_cfg('Dog27-Narrow-Bridge')
    model=get_spec().compile(); data=mujoco.MjData(model)
    def width(task):
        q=task.scene.entities['robot'].init_state.joint_pos
        for name in DOG27_LEG_JOINT_NAMES:
            j=model.joint(name); data.qpos[j.qposadr[0]]=q[name]
        mujoco.mj_forward(model,data)
        lo=[]; hi=[]
        for name in b.WHEELS:
            i=model.geom(name).id
            a=torch.tensor(data.geom_xmat[i].reshape(3,3)[1,2])
            e=b.cylinder_extent(a).item()
            lo.append(data.geom_xpos[i,1]-e);hi.append(data.geom_xpos[i,1]+e)
        return max(hi)-min(lo)
    assert .365 < width(cfg) < .37
    assert width(load_env_cfg('Dog27-Flat-Blind')) > .43
    assert cfg.scene.entities['robot'].articulation.actuators[0].stiffness==80


def fake_env(monkeypatch, span=.37, y=0., x=2., bottom=.1, contact=True):
    pos=torch.tensor([[[x,y,.2]]*4])
    robot=NS(data=NS(root_link_pos_w=torch.tensor([[x,y,.5]]),
                     projected_gravity_b=torch.tensor([[0.,0.,-1.]])))
    scene={'robot':robot,'wheel_ground_contact':NS(data=NS(found=torch.full((1,4,1),contact)))}
    class Scene(dict): pass
    s=Scene(scene);s.env_origins=torch.zeros(1,3)
    env=NS(scene=s,num_envs=1,device='cpu',common_step_counter=2,extras={},
           episode_length_buf=torch.tensor([2]))
    def geometry(_):
        return pos,torch.tensor([span]),torch.full((1,4),y-.18),torch.full((1,4),y+.18),torch.full((1,4),bottom)
    monkeypatch.setattr(b,'wheel_geometry',geometry)
    return env,pos


def test_exact_limit_and_airborne_tires_count(monkeypatch):
    env,_=fake_env(monkeypatch,span=.4,bottom=.8,contact=False)
    assert b.bridge_failure(env).item()
    assert not b.bridge_complete(env).item()


def test_bypass_never_counts_as_crossing(monkeypatch):
    env,pos=fake_env(monkeypatch,x=4.4,bottom=0.)
    assert not b.bridge_complete(env).item()
    env._bridge_state_step=None;pos[...,0]=2.;pos[...,1]=.04
    env.scene['robot'].data.root_link_pos_w[:,1]=.04
    # Geometry helper bounds depend on its initial y; construct actual off-lane case.
    env,_=fake_env(monkeypatch,x=2.,y=.04)
    assert b.bridge_failure(env).item()


def test_success_requires_supported_on_bridge_then_far_edge(monkeypatch):
    env,pos=fake_env(monkeypatch)
    assert not b.bridge_complete(env).item()
    assert env._bridge_visited.item()
    pos[...,0]=4.4
    env.common_step_counter+=1
    # Leaving the edge in the air is not a completed crossing.
    assert not b.bridge_complete(env).item()
    env.common_step_counter+=1
    monkeypatch.setattr(b,'wheel_geometry',lambda _: (
        pos,torch.tensor([.37]),torch.full((1,4),-.18),torch.full((1,4),.18),
        torch.zeros(1,4)))
    assert b.bridge_complete(env).item()


def test_no_contact_cannot_arm_success(monkeypatch):
    env,_=fake_env(monkeypatch,contact=False)
    b.bridge_state(env)
    assert not env._bridge_visited.item()


def test_substep_width_violation_latches_until_reset(monkeypatch):
    env,_=fake_env(monkeypatch,span=.41)
    assert b.monitor_width(env).item() > .4
    # A brief excursion must still fail even after returning to a narrow pose.
    safe_geometry=lambda _: (torch.tensor([[[2.,0.,.2]]*4]), torch.tensor([.37]),
                             torch.full((1,4),-.18),torch.full((1,4),.18),
                             torch.full((1,4),.1))
    monkeypatch.setattr(b,'wheel_geometry',safe_geometry)
    assert b.bridge_failure(env).item()
    monkeypatch.setattr(b,'reset_root_state_uniform',lambda *a,**kw: None)
    b.reset_bridge(env,torch.tensor([0]),{}, {})
    env.common_step_counter+=1
    assert not b.bridge_failure(env).item()
    assert env._bridge_width_peak.item()==0.


def test_climb_rewards_only_once_and_require_contact(monkeypatch):
    env,pos=fake_env(monkeypatch)
    pos[:,2:,0]=.6
    assert b.front_climb_reward(env).item()
    assert not b.all_climb_reward(env).item()
    pos[:,2:,0]=2.
    env.common_step_counter+=1
    assert not b.front_climb_reward(env).item()
    assert b.all_climb_reward(env).item()
    # Leaving and mounting the bridge again must not pay the bonuses again.
    pos[...,0]=.6;env.common_step_counter+=1;b.bridge_state(env)
    pos[...,0]=2.;env.common_step_counter+=1
    assert not b.front_climb_reward(env).item()
    assert not b.all_climb_reward(env).item()


def test_floor_contact_does_not_count_on_two_cm_step(monkeypatch):
    env,_=fake_env(monkeypatch,bottom=0.)
    monkeypatch.setattr(b,'bridge_height',lambda _:torch.tensor([.02]))
    assert not b.front_climb_reward(env).item()
    assert not b.all_climb_reward(env).item()


def test_curriculum_promotes_demotes_and_caps_at_ten_cm(monkeypatch):
    env,_=fake_env(monkeypatch)
    origins=torch.zeros(5,1,3);origins[:,0,0]=torch.arange(5)*8
    env.scene.terrain=NS(cfg=NS(terrain_generator=NS(curriculum=True,sub_terrains={'narrow_bridge':None})),
        terrain_levels=torch.zeros(1,dtype=torch.long),terrain_types=torch.zeros(1,dtype=torch.long),
        terrain_origins=origins,env_origins=env.scene.env_origins)
    success=torch.tensor([True]);monkeypatch.setattr(b,'bridge_complete',lambda _:success)
    ids=torch.tensor([0])
    b.bridge_curriculum(env,ids)
    assert env.scene.terrain.terrain_levels.item()==0
    b.bridge_curriculum(env,ids)
    assert env.scene.terrain.terrain_levels.item()==1
    assert env.scene.env_origins[0,0].item()==8
    success[:]=False
    for _ in range(3): b.bridge_curriculum(env,ids)
    assert env.scene.terrain.terrain_levels.item()==0
    success[:]=True;env.scene.terrain.terrain_levels[:]=4
    for _ in range(2): b.bridge_curriculum(env,ids)
    assert env.scene.terrain.terrain_levels.item()==4
    assert abs(b.bridge_height(env).item()-.1)<1e-6


def test_generated_curriculum_keeps_bridge_width_and_length():
    for level in range(5):
        spec=mujoco.MjSpec();spec.worldbody.add_body(name='terrain')
        out=b.NarrowBridgeTerrainCfg().function(level/4,spec,np.random.default_rng(0))
        geom=out.geometries[1].geom
        np.testing.assert_allclose(geom.size[:2],[1.5,.2])
        assert abs(2*geom.size[2]-.02*(level+1))<1e-6
    play=load_env_cfg('Dog27-Narrow-Bridge',play=True)
    assert not play.curriculum
    assert play.scene.terrain.terrain_generator.sub_terrains['narrow_bridge'].fixed_height==.1


def test_flat_turns_do_not_trigger_lane_failure_but_width_still_applies(monkeypatch):
    env,_=fake_env(monkeypatch,y=1.2)
    env.scene.terrain=NS(cfg=NS(terrain_generator=NS(curriculum=False,
        sub_terrains={'narrow_bridge':None,'flat_maneuver':None})),terrain_types=torch.tensor([1]))
    assert not b.bridge_failure(env).item()
    assert not b.front_climb_reward(env).item()
    assert not b.bridge_complete(env).item()
    env._bridge_width_violation=torch.tensor([True]);env.common_step_counter+=1
    assert b.bridge_failure(env).item()


def test_zero_command_wheel_penalty_is_separate_and_turn_is_not_zero():
    qd=torch.zeros(1,16);qd[:,12:]=10.
    cmd=torch.zeros(1,3)
    env=NS(scene={'robot':NS(data=NS(joint_vel=qd))},
        command_manager=NS(get_command=lambda _:cmd))
    assert b.zero_command_joint_velocity(env,NS(joint_ids=list(range(12)))).item()==0.
    assert b.zero_command_joint_velocity(env,NS(joint_ids=list(range(12,16)))).item()==100.
    cmd[:,2]=.3
    assert b.zero_command_joint_velocity(env,NS(joint_ids=list(range(12,16)))).item()==0.


def test_commands_cover_left_right_turns_and_do_not_turn_on_bridge(monkeypatch):
    cfg=load_env_cfg('Dog27-Narrow-Bridge').commands['twist']
    env=NS(num_envs=1024,device='cpu')
    bridge=torch.arange(1024)<512
    monkeypatch.setattr(b,'bridge_mask',lambda _:bridge)
    cmd=object.__new__(b.BridgeManeuverCommand)
    cmd._env=env;cmd.cfg=cfg
    cmd.vel_command_b=torch.zeros(1024,3);cmd.vel_command_w=torch.zeros(1024,3)
    for name in ('is_standing_env','is_world_env','is_heading_env','is_forward_env'):
        setattr(cmd,name,torch.zeros(1024,dtype=torch.bool))
    cmd._resample_command(torch.arange(1024))
    assert (cmd.vel_command_b[:512,0]==.3).all()
    assert (cmd.vel_command_b[:512,1:]==0.).all()
    yaw=cmd.vel_command_b[512:,2]
    assert (yaw>.2).any() and (yaw<-.2).any()
    assert (cmd.vel_command_b[512:,0]==0.).any()
    assert .25<cmd.is_standing_env[512:].float().mean()<.55
