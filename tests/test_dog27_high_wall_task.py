from types import SimpleNamespace as S
import torch
import numpy as np
import mujoco
from src.tasks.velocity.config.dog27.high_wall.high_wall_env_cfg import dog27_high_wall_env_cfg,dog27_high_wall_ppo_runner_cfg
from src.tasks.velocity.config.dog27.high_wall.mdp.high_wall import classify
from src.tasks.velocity.config.dog27.locomotion.mdp.stair_lane import wall_height,HighWallCfg


def test_separate_task_keeps_blind_control_and_own_terrain():
    from src.tasks.velocity.config.dog27.locomotion.env_cfgs import dog27_rough_blind_env_cfg
    cfg=dog27_high_wall_env_cfg();base=dog27_rough_blind_env_cfg()
    assert set(cfg.scene.terrain.terrain_generator.sub_terrains)=={'flat','high_wall'}
    assert cfg.scene.terrain.terrain_generator.sub_terrains['high_wall'].proportion==.8
    assert 'pyramid_stairs' in base.scene.terrain.terrain_generator.sub_terrains
    assert list(cfg.observations['actor'].terms)==list(base.observations['actor'].terms)
    assert cfg.observations['actor'].history_length==5 and 'phase' not in cfg.observations['actor'].terms
    assert cfg.actions['joint_pos'].scale==base.actions['joint_pos'].scale==.35
    assert 'wall_completion' in cfg.rewards and 'commanded_uphill_progress' not in cfg.rewards
    assert 'course_performance' not in cfg.metrics
    assert dog27_high_wall_ppo_runner_cfg().experiment_name=='dog27_high_wall'


def test_play_geometry_and_success_detection_use_same_30cm_height():
    cfg=dog27_high_wall_env_cfg(play=True);g=cfg.scene.terrain.terrain_generator
    spec=mujoco.MjSpec();spec.worldbody.add_body(name='terrain')
    result=g.sub_terrains['high_wall'].function(0,spec,np.random.default_rng(42))
    assert len(result.geometries)==4
    for geom in result.geometries[1:]:np.testing.assert_allclose(2*np.asarray(geom.geom.size),[.08,.8,.3])
    env=S(scene=S(terrain=S(cfg=S(terrain_generator=g),terrain_levels=torch.zeros(2,dtype=torch.long))))
    torch.testing.assert_close(wall_height(env),torch.tensor([.3,.3]))
    assert cfg.curriculum=={} and g.curriculum


def test_two_walls_success_no_attempt_neutral_fall_failure():
    success,failure=classify(torch.tensor([2,1,0,3]),torch.tensor([False,False,False,True]),torch.tensor([1.,1.,0.,1.]),torch.ones(4)*20)
    assert success.tolist()==[True,False,False,False]
    assert failure.tolist()==[False,True,False,True]


def test_registration():
    import src.tasks
    from mjlab.tasks.registry import load_env_cfg
    cfg=load_env_cfg('Dog27-High-Wall')
    assert set(cfg.curriculum)=={'wall_height'}
