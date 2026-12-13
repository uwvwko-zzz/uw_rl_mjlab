from types import SimpleNamespace as S
import torch
from src.tasks.velocity.config.dog27.locomotion.mdp.terrain_diagnostics import log_terrain_progress


def test_per_type_levels_and_episode_weighted_wall_counts():
    terrain=S(cfg=S(terrain_generator=S(sub_terrains={'flat':None,'high_wall':None},num_rows=3)),
              terrain_types=torch.tensor([0,0,1,1]),terrain_levels=torch.tensor([0,2,1,0]))
    class Scene(dict): pass
    scene=Scene();scene.terrain=terrain
    env=S(scene=scene,device='cpu',extras={'log':{}},_wall_progress={
        'passed':torch.ones(4,3,4,dtype=torch.bool),'invalid':torch.zeros(4,3,dtype=torch.bool),
        'done':torch.tensor([[0,0,0],[0,0,0],[1,1,1],[1,0,0]],dtype=torch.bool)})
    log_terrain_progress(env,torch.tensor([1,2,3]),torch.tensor([1,0,1]))
    log=env.extras['log']
    assert log['Terrain/flat/mean_level']==1
    assert log['Terrain/high_wall/mean_level']==.5
    assert log['Terrain/high_wall/level_increased_fraction_total']==.5
    assert log['Terrain/high_wall/level_decreased_fraction_total']==.5
    assert log['Terrain/high_wall/wall_1_completed_fraction_total']==1
    assert log['Terrain/high_wall/wall_3_completed_fraction_total']==.5
    log_terrain_progress(env,torch.tensor([3]),torch.tensor([0]))
    torch.testing.assert_close(log['Terrain/high_wall/wall_3_completed_fraction_total'],torch.tensor(1/3))
