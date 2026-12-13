"""Thin-wall geometry and blind-policy curriculum configuration."""
import mujoco
import numpy as np
import pytest
from src.tasks.velocity.config.dog27.locomotion.mdp.stair_lane import HighWallCfg
from src.tasks.velocity.config.dog27.locomotion.env_cfgs import dog27_rough_blind_env_cfg

@pytest.mark.parametrize('difficulty,height',[(0.,.05),(.325,.175),(.65,.30)])
def test_wall_dimensions(difficulty,height):
    spec=mujoco.MjSpec()
    spec.worldbody.add_body(name='terrain')
    result=HighWallCfg(proportion=.1).function(difficulty,spec,np.random.default_rng(42))
    assert len(result.geometries)==4
    for geom in result.geometries[1:]:
        np.testing.assert_allclose(2*np.asarray(geom.geom.size),[.08,.8,height])
    np.testing.assert_allclose(result.origin,[1,4,0])

def test_rough_wall_weight_and_blind_observations():
    cfg=dog27_rough_blind_env_cfg()
    terrains=cfg.scene.terrain.terrain_generator.sub_terrains
    assert terrains['high_wall'].proportion==.1
    assert sum(t.proportion for t in terrains.values())==pytest.approx(1.)
    assert 'stair_lane' not in terrains and 'stair_lane20' not in terrains
    assert terrains['flat'].proportion==pytest.approx(.18)
    assert 'phase' not in cfg.observations['actor'].terms
    assert 'height_scan' not in cfg.observations['actor'].terms


def test_crossing_once_and_reject_bypass():
    import torch
    from types import SimpleNamespace as S
    from src.tasks.velocity.config.dog27.locomotion.mdp.stair_lane import update_wall_progress, WALL_X
    positions=torch.zeros(2,4,3);positions[:,:,2]=.097
    robot=S(data=S(body_link_pos_w=positions,projected_gravity_b=torch.tensor([[0.,0.,-1.]]*2)),
            find_bodies=lambda *a,**kw:(list(range(4)),None))
    terrain=S(cfg=S(terrain_generator=S(sub_terrains={'high_wall':None},num_rows=5)),
              terrain_types=torch.zeros(2,dtype=torch.long),terrain_levels=torch.zeros(2,dtype=torch.long))
    env=S(num_envs=2,device='cpu',common_step_counter=0,step_dt=.02,
          scene={'robot':robot,'wheel_ground_contact':S(data=S(found=torch.ones(2,4))),},
          _unused=None)
    class Scene(dict): pass
    env.scene=Scene(env.scene);env.scene.terrain=terrain
    env.scene.env_origins=torch.zeros(2,3)
    update_wall_progress(env)
    total=torch.zeros(2)
    for x in WALL_X:
        # First robot crosses above the wall; second goes around its side.
        for xx,z in [(x-.2,.2),(x+.01,.2),(x+.3,.097)]:
            positions[:,:,0]=xx;positions[:,:,2]=z
            positions[1,:,1]=.7
            env.common_step_counter+=1
            total+=update_wall_progress(env)['pulse']
        positions[1,:,1]=0. # Returning to centre after bypass must not help.
        for _ in range(8):
            env.common_step_counter+=1
            state=update_wall_progress(env);total+=state['pulse']
            assert update_wall_progress(env) is state
    torch.testing.assert_close(total,torch.tensor([3.,0.]))
    assert state['done'][0].all() and not state['done'][1].any()
    assert state['invalid'][1].all()
    assert state['pulse'].sum()==0


def test_restored_baseline_rewards_match_saved_training_config():
    from pathlib import Path
    import yaml
    snapshot=Path('logs/dog_27/params/env.yaml')
    if not snapshot.is_file():
        pytest.skip('历史训练配置未保存在当前工作区')
    saved=yaml.load(snapshot.read_text(),Loader=yaml.BaseLoader)
    cfg=dog27_rough_blind_env_cfg()
    assert set(cfg.rewards)==set(saved['rewards'])|{'wall_completion'}
    for name,term in saved['rewards'].items():
        assert cfg.rewards[name].weight==float(term['weight'])
    assert cfg.commands['twist'].rel_standing_envs==float(saved['commands']['twist']['rel_standing_envs'])
    for name,term in saved['scene']['terrain']['terrain_generator']['sub_terrains'].items():
        assert cfg.scene.terrain.terrain_generator.sub_terrains[name].proportion==pytest.approx(.9*float(term['proportion']))
