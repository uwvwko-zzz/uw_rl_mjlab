from types import SimpleNamespace as S
import numpy as np
import torch
import mujoco
from src.assets.robots.dog27.stones_vision import camera_quat,stone_layout
from src.tasks.velocity.config.dog27.stones.mdp.stones_vision import SteppingStonesCfg,preprocess_depth,course_state,update_course,ground_failure
from src.tasks.velocity.config.dog27.stones.stones_env_cfg import dog27_stones_vision_env_cfg,dog27_stones_vision_ppo_runner_cfg


def test_camera_points_forward_and_down_with_correct_image_up():
    rotation=np.zeros(9);mujoco.mju_quat2Mat(rotation,np.array(camera_quat()));rotation=rotation.reshape(3,3)
    np.testing.assert_allclose(-rotation[:,2],[np.cos(np.deg2rad(50)),0,-np.sin(np.deg2rad(50))],atol=1e-8)
    np.testing.assert_allclose(rotation[:,1],[np.sin(np.deg2rad(50)),0,np.cos(np.deg2rad(50))],atol=1e-8)


def test_final_stones_match_rc27_geometry():
    centres,size,height=stone_layout(1)
    assert len(centres)==6 and abs(size-.2)<1e-8 and abs(height-.1)<1e-8
    spec=mujoco.MjSpec();spec.worldbody.add_body(name='terrain')
    output=SteppingStonesCfg().function(1,spec,np.random.default_rng(42))
    assert len(output.geometries)==9
    for geom in output.geometries[3:]:np.testing.assert_allclose(2*np.array(geom.geom.size),[.2,.2,.1])
    assert stone_layout(0)[1]>size


def test_depth_normalization_is_finite_and_does_not_use_privileged_terrain():
    actual=preprocess_depth(torch.tensor([float('nan'),float('inf'),0.,.01,1.5,5.]))
    torch.testing.assert_close(actual,torch.tensor([1.,1.,1.,.05/3,.5,1.]))
    cfg=dog27_stones_vision_env_cfg();rl=dog27_stones_vision_ppo_runner_cfg()
    assert rl.actor.class_name=='CNNModel' and rl.obs_groups['actor']==('actor','depth')
    assert 'goal_relative' not in cfg.observations['actor'].terms
    assert 'height_scan' not in cfg.observations['actor'].terms
    assert cfg.observations['actor'].history_length==5
    assert 'goal_relative' in cfg.observations['critic'].terms
    assert 'course_progress' in cfg.observations['critic'].terms
    assert 'course_progress' not in cfg.observations['actor'].terms
    assert 'wall_completion' not in cfg.rewards and 'course_performance' not in cfg.metrics


def mock_course():
    class Scene(dict):pass
    pos=torch.tensor([[[.6,.2,.097]]*4])
    robot=S(data=S(body_link_pos_w=pos,root_link_pos_w=pos[:,0],projected_gravity_b=torch.tensor([[0.,0.,-1.]])),find_bodies=lambda *a,**k:(list(range(4)),None))
    scene=Scene(robot=robot,wheel_ground_contact=S(data=S(found=torch.ones(1,4))))
    scene.env_origins=torch.zeros(1,3)
    scene.terrain=S(cfg=S(terrain_generator=S(num_rows=8,sub_terrains={'stepping_stones':SteppingStonesCfg(fixed_difficulty=1.)})),terrain_levels=torch.zeros(1,dtype=torch.long))
    env=S(num_envs=1,device='cpu',scene=scene,command_manager=S(get_command=lambda _:torch.tensor([[.25,0.,0.]])),common_step_counter=0,step_dt=.02,episode_length_buf=torch.tensor([100]))
    return env,pos


def test_contact_and_finish_rewards_are_one_shot_and_floor_bypass_fails():
    env,pos=mock_course()
    state=update_course(env);assert state['pulse'][0]==1
    env.common_step_counter+=1;assert update_course(env)['pulse'][0]==0
    pos[:,:,2]=-.003 # wheel bottom=-.1: lower floor under final 10cm course
    assert ground_failure(env)[0]
    pos[:,:,:]=torch.tensor([2.6,0.,.097]);state['visited'][0,:5]=True
    env.common_step_counter+=1;assert not update_course(env)['done'][0]
    state['visited'][0,5]=True
    env.common_step_counter+=1;state=update_course(env)
    assert state['finish_pulse'][0]==1
    assert state['done'][0]
    env.common_step_counter+=1;assert update_course(env)['finish_pulse'][0]==0


def test_random_stone_positions_and_reward_metadata_agree():
    spec=mujoco.MjSpec();spec.worldbody.add_body(name='terrain')
    cfg=SteppingStonesCfg(position_jitter=.025)
    result=cfg.function(1,spec,np.random.default_rng(7))
    locations=result.flat_patches['stone_centres']
    assert not np.allclose(locations[:,:2],np.array([[1+x,4+y] for x,y in stone_layout(1)[0]]))
    for location,geom in zip(locations,result.geometries[3:]):
        np.testing.assert_allclose(location[:2],np.array(geom.geom.pos)[:2])
        assert abs(location[2]-.1)<1e-8


def test_approach_does_not_reward_repeating_the_same_motion():
    env,pos=mock_course()
    pos[:,:,0]=0.
    assert update_course(env)['approach'][0]==0
    for x, earns in ((.02,True), (0.,False), (.02,False), (.03,True)):
        pos[:,:,0]=x
        env.common_step_counter+=1
        assert bool(update_course(env)['approach'][0]>0)==earns


def test_stones_must_be_landed_on_in_course_order_by_the_lead_wheel():
    env,pos=mock_course()
    pos[:,:,:]=torch.tensor([.9,-.2,.097])  # Second stone, approached before the first.
    assert update_course(env)['pulse'][0]==0
    pos[0,0]=torch.tensor([.6,.2,.097])  # Wrong front wheel on the first stone.
    env.common_step_counter+=1
    assert update_course(env)['pulse'][0]==0
    pos[0,1]=torch.tensor([.6,.2,.097])
    env.common_step_counter+=1
    state=update_course(env)
    assert state['visited'][0,0] and not state['visited'][0,3]
    pos[0,0]=torch.tensor([.9,-.2,.097])
    env.common_step_counter+=1
    assert update_course(env)['visited'][0,3]


def test_rc_teacher_and_student_use_unmodified_competition_geometry():
    from pathlib import Path
    import xml.etree.ElementTree as ET
    from src.tasks.velocity.config.dog27.stones.stones_env_cfg import dog27_rc_stones_env_cfg
    xml=Path(__file__).resolve().parents[1]/'sim2sim/dog27/maps/obstacle_course_2027.xml'
    boxes=ET.parse(xml).findall(".//body[@name='stepping_stones']/geom")
    for teacher in (True,False):
        cfg=dog27_rc_stones_env_cfg(teacher=teacher)
        assert ('depth' in cfg.observations)==(not teacher)
        assert set(cfg.curriculum)==({'start_state'} if teacher else set())
        sub=next(iter(cfg.scene.terrain.terrain_generator.sub_terrains.values()))
        spec=mujoco.MjSpec()
        spec.worldbody.add_body(name='terrain')
        generated=sub.function(1.,spec,np.random.default_rng(1)).geometries[1:]
        assert len(generated)==len(boxes)==8
        for actual,expected in zip(generated,boxes):
            np.testing.assert_allclose(actual.geom.size,np.fromstring(expected.attrib['size'],sep=' '))
            np.testing.assert_allclose(actual.geom.pos-np.array([1.,4.,0.]),np.fromstring(expected.attrib['pos'],sep=' '))


def test_teacher_curriculum_extends_all_stones_without_moving_their_far_edges():
    cfg=SteppingStonesCfg(fixed_difficulty=1.,rc_size_curriculum=True)
    for difficulty,lengths in ((0.,[.30]+[.50]*5),(1.,[.20]*6)):
        spec=mujoco.MjSpec()
        spec.worldbody.add_body(name='terrain')
        stones=cfg.function(difficulty,spec,np.random.default_rng(2)).geometries[3:]
        np.testing.assert_allclose([2*g.geom.size[0] for g in stones],lengths)
        np.testing.assert_allclose([g.geom.pos[0]+g.geom.size[0] for g in stones],
                                   [1+x+.1 for x,_ in stone_layout(1.)[0]])


def test_extended_surface_counts_as_right_one_only_on_early_levels():
    env,pos=mock_course()
    terrain=env.scene.terrain
    terrain.cfg.terrain_generator.num_rows=5
    terrain.cfg.terrain_generator.sub_terrains['stepping_stones'].rc_size_curriculum=True
    state=course_state(env)
    state['visited'][0,0]=True
    pos[0,0]=torch.tensor([.68,-.2,.097])
    terrain.terrain_levels[0]=4
    assert update_course(env)['pulse'][0]==0
    terrain.terrain_levels[0]=0
    env.common_step_counter+=1
    assert update_course(env)['visited'][0,3]


def test_depth_history_lags_and_per_environment_reset():
    from src.tasks.velocity.config.dog27.stones.mdp.stones_vision import depth_history_observation
    camera=S(data=S(depth=torch.zeros((2,1,1,1))))
    env=S(scene={'front_depth':camera},num_envs=2,device='cpu',common_step_counter=0)
    for step in range(13):
        env.common_step_counter=step
        camera.data.depth.fill_((step+1)*.15)
        out=depth_history_observation(env)
    torch.testing.assert_close(out[0,:,0,0],torch.tensor([.65,.45,.25,.05]))
    env._stones_depth_valid[0]=False
    env.common_step_counter+=1
    camera.data.depth.fill_(2.1)
    out=depth_history_observation(env)
    torch.testing.assert_close(out[:,:,0,0],torch.tensor([[.7]*4,[.7,.5,.3,.1]]))
