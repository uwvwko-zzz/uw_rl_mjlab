import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from src.tasks.velocity.config.dog27.backflip_clearance_env_cfg import (
    ClearanceRunner, wheel_gap,
)


def test_wheel_gap_distinguishes_tread_and_axle():
    delta = torch.tensor([[.127, 0., 0.], [0., .0545, 0.], [.09, 0., 0.]])
    gap = wheel_gap(delta, torch.tensor([0., 1., 0.]), torch.eye(3), torch.full((3,), .02))
    torch.testing.assert_close(gap, torch.tensor([.01, .01, -.027]))


def test_finetune_preserves_policy_interface_and_landing_rewards():
    task = 'Dog27-Backflip-Clearance'
    base = load_env_cfg('Dog27-Backflip-Contact')
    assert load_runner_cls(task) is ClearanceRunner
    assert load_rl_cfg(task).algorithm.schedule == 'fixed'
    assert 'mature' not in base.rewards['liftoff'].params
    for play in (False, True):
        cfg = load_env_cfg(task, play=play)
        assert cfg.rewards['liftoff'].params['mature']
        for group in ('actor', 'critic'):
            assert list(cfg.observations[group].terms) == list(base.observations[group].terms)
        for key in ('progress', 'late_progress', 'landing', 'success'):
            assert cfg.rewards[key].weight == base.rewards[key].weight
        assert cfg.rewards['clean_tuck'].weight < base.rewards['clean_tuck'].weight
        assert cfg.rewards['leg_pair_impact'].weight < 0
        assert cfg.rewards['rim_clearance'].weight < 0
