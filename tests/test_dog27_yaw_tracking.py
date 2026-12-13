from types import SimpleNamespace
import torch
from src.tasks.velocity.config.dog27.locomotion.mdp.tracking import yaw_rate_error
from src.tasks.velocity.config.dog27.locomotion.env_cfgs import dog27_rough_blind_env_cfg, dog27_flat_blind_env_cfg


def test_yaw_cost_tracks_command_and_penalizes_large_errors():
    actual=torch.tensor([[0.,0.,0.],[0.,0.,.3],[0.,0.,-.3],[0.,0.,.6],[0.,0.,1.],[0.,0.,-1.]])
    command=torch.zeros_like(actual);command[4:,2]=1.
    robot=SimpleNamespace(data=SimpleNamespace(root_link_ang_vel_b=actual))
    env=SimpleNamespace(scene={'robot':robot},command_manager=SimpleNamespace(get_command=lambda _:command))
    cost=yaw_rate_error(env,'twist')
    torch.testing.assert_close(cost[:5],torch.tensor([0.,.5,.5,1.5,0.]))
    assert cost[5]>cost[3]


def test_restored_tasks_do_not_enable_additional_yaw_error_cost():
    for cfg in (dog27_rough_blind_env_cfg(),dog27_flat_blind_env_cfg()):
        assert 'yaw_rate_error' not in cfg.rewards
        assert 'track_angular_velocity' in cfg.rewards
