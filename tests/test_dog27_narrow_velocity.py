"""Narrow velocity task: command-centered rewards and real wide-step evidence."""
from types import SimpleNamespace as NS
import mujoco
import numpy as np
import torch
import src.tasks
from mjlab.tasks.registry import load_env_cfg
from src.tasks.velocity.config.dog27.narrow_velocity.mdp import narrow_velocity as n


class Scene(dict):
    pass


def fake_env():
    scene=Scene(robot=NS(data=NS(root_link_lin_vel_b=torch.zeros(1,3),
        root_link_ang_vel_b=torch.zeros(1,3),projected_gravity_b=torch.tensor([[0.,0.,-1.]]))))
    scene.env_origins=torch.zeros(1,3)
    origins=torch.zeros(5,2,3);origins[:,1,0]=torch.arange(5)*12
    scene.terrain=NS(cfg=NS(terrain_generator=NS(curriculum=True,
        sub_terrains={'flat':None,'wide_step':None})),terrain_types=torch.tensor([1]),
        terrain_levels=torch.tensor([0]),terrain_origins=origins,env_origins=scene.env_origins)
    scene['wheel_ground_contact']=NS(data=NS(found=torch.ones(1,4,1)))
    cmd=torch.zeros(1,3)
    env=NS(scene=scene,num_envs=1,device='cpu',common_step_counter=1,
        episode_length_buf=torch.tensor([10]),extras={},
        command_manager=NS(get_command=lambda _:cmd))
    return env,cmd


def test_config_has_no_route_or_phase_and_keeps_blind_actor():
    cfg=load_env_cfg('Dog27-Narrow-Velocity')
    assert not any(k.startswith('bridge_') for k in cfg.rewards)
    assert not any(k.startswith('bridge_') for k in cfg.terminations)
    assert 'bridge_relative' not in cfg.observations['critic'].terms
    assert 'wheel_width' in cfg.observations['critic'].terms
    assert 'height_scan' in cfg.observations['critic'].terms
    assert list(cfg.observations['actor'].terms)==[
        'base_ang_vel','projected_gravity','command','joint_pos','joint_vel','wheel_joint_vel','actions']
    assert cfg.observations['actor'].history_length==5
    assert cfg.terminations['map_boundary'].time_out
    assert not cfg.commands['twist'].heading_command
    assert cfg.rewards['zero_command_wheel_velocity'].weight==-.04
    assert cfg.scene.terrain.terrain_generator.size==(12.,12.)


def test_velocity_reward_prefers_target_over_overspeed_and_reverse():
    env,cmd=fake_env();cfg=load_env_cfg('Dog27-Narrow-Velocity')
    def reward(desired,actual):
        cmd[:,0]=desired;env.scene['robot'].data.root_link_lin_vel_b[:,0]=actual
        return (2*cfg.rewards['track_linear_velocity'].func(env,std=.25,command_name='twist')
                -.5*n.velocity_error(env)).item()
    for desired in (-.5,0.,.3,.5):
        optimum=reward(desired,desired)
        assert optimum==2.
        for wrong in (desired-.3,desired+.3,-desired if desired else .5):
            assert reward(desired,wrong)<optimum
    assert reward(.3,.6)<reward(.3,.3)
    assert reward(-.5,.5)<0.


def test_balanced_commands_cover_backward_point_five_and_pure_turns(monkeypatch):
    cfg=load_env_cfg('Dog27-Narrow-Velocity').commands['twist']
    env=NS(num_envs=10000,device='cpu',common_step_counter=17)
    cmd=object.__new__(n.NarrowVelocityCommand);cmd._env=env;cmd.cfg=cfg
    cmd.vel_command_b=torch.zeros(10000,3);cmd.vel_command_w=torch.zeros(10000,3)
    cmd.sample_step=torch.zeros(10000,dtype=torch.long)
    for key in ('is_standing_env','is_heading_env','is_world_env','is_forward_env'):
        setattr(cmd,key,torch.zeros(10000,dtype=torch.bool))
    cmd._resample_command(torch.arange(10000))
    vx,yaw=cmd.vel_command_b[:,0],cmd.vel_command_b[:,2]
    assert .27<((vx==0)&(yaw==0)).float().mean()<.33
    assert .22<(vx>.1).float().mean()<.28
    assert .22<(vx<-.1).float().mean()<.28
    assert ((vx>.49)&(vx<.51)).any() and ((vx<-.49)&(vx>-.51)).any()
    assert .17<((vx==0)&(yaw!=0)).float().mean()<.23
    assert (cmd.sample_step==17).all()


def test_step_geometry_is_wide_and_curriculum_height_exact():
    for level in range(5):
        spec=mujoco.MjSpec();spec.worldbody.add_body(name='terrain')
        out=n.WideStepTerrainCfg().function(level/4,spec,np.random.default_rng(0))
        p=out.geometries[1].geom
        np.testing.assert_allclose(p.size[:2],[1.5,4.5])
        assert abs(2*p.size[2]-.02*(level+1))<1e-6
        np.testing.assert_allclose(out.origin,[6.,6.,0.])
    spec=mujoco.MjSpec();spec.worldbody.add_body(name='terrain')
    assert len(n.WideStepTerrainCfg(step=False).function(1.,spec,None).geometries)==1


def test_climb_requires_top_support_and_is_not_reward_or_terminal(monkeypatch):
    env,_=fake_env();bottom=torch.zeros(1,4)
    def geometry(_):
        pos=torch.zeros(1,4,3)
        return pos,torch.tensor([.37]),torch.zeros(1,4),torch.zeros(1,4),bottom
    monkeypatch.setattr(n.shared,'wheel_geometry',geometry)
    assert not n.climb_state(env).item()  # floor contact is not a 2 cm climb
    bottom[:]=.02;env.common_step_counter+=1
    assert n.climb_state(env).item()
    assert not n.width_failure(env).item()
    cfg=load_env_cfg('Dog27-Narrow-Velocity')
    assert not any('climb' in k or 'progress' in k or 'complete' in k for k in cfg.rewards)


def test_course_does_not_advance_for_ground_motion_without_climbing(monkeypatch):
    env,_=fake_env();env._narrow_climbed=torch.tensor([False]);env._narrow_attempted=torch.tensor([False])
    monkeypatch.setattr(n,'climb_state',lambda _:env._narrow_climbed)
    for _ in range(5):n.height_curriculum(env,torch.tensor([0]))
    assert env.scene.terrain.terrain_levels.item()==0
    env._narrow_attempted[:]=True;env._narrow_climbed[:]=True
    for _ in range(2):n.height_curriculum(env,torch.tensor([0]))
    assert env.scene.terrain.terrain_levels.item()==1
    env._narrow_climbed[:]=False
    for _ in range(3):n.height_curriculum(env,torch.tensor([0]))
    assert env.scene.terrain.terrain_levels.item()==0
    env.scene.terrain.terrain_levels[:]=4;env._narrow_climbed[:]=True
    for _ in range(2):n.height_curriculum(env,torch.tensor([0]))
    assert env.scene.terrain.terrain_levels.item()==4
