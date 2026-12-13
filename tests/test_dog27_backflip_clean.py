import math
from types import SimpleNamespace

import torch

from src.tasks.velocity.config.dog27.backflip.backflip_clean_env_cfg import (
    clean_finish,
    dog27_backflip_clean_env_cfg,
    next_pressure,
    self_contact,
)
from src.tasks.velocity.config.dog27.backflip.backflip_fold_env_cfg import (
    dog27_backflip_fold_env_cfg,
)


def test_curriculum_needs_actual_success_and_can_back_off():
    level = torch.tensor(.5)
    for wins, trials, expected in [(0, 0, .5), (30, 30, .5), (60, 100, .525),
                                    (50, 100, .5), (20, 100, .45)]:
        torch.testing.assert_close(next_pressure(level, torch.tensor(wins), torch.tensor(trials)),
                                   torch.tensor(expected))


def test_contact_earlier_in_attempt_disqualifies_even_if_standing_now():
    data = SimpleNamespace(found=torch.zeros(6, 1), force_history=torch.zeros(6, 1, 4, 3),
                           dist_history=torch.zeros(6, 1, 4))
    data.found[0] = 1
    data.force_history[1, 0, 3, 0] = .001
    data.dist_history[2, 0, 2] = -.0001
    hit = self_contact(data)
    data.found.zero_()
    data.force_history.zero_()
    data.dist_history.zero_()
    hit |= self_contact(data)
    stable = torch.tensor([True, True, True, False, True, True])
    turns = torch.full((6,), math.tau)
    turns[4] -= math.radians(25)
    assert clean_finish(stable, hit, turns).tolist() == [False]*5 + [True]


def test_native_clean_config():
    for play in (True, False):
        cfg = dog27_backflip_clean_env_cfg(play=play)
        assert cfg.commands['side_roll'].assisted_fraction == 0.
        assert cfg.scene.entities['robot'].collisions[0].conaffinity == 1
        assert 'front_fold' not in cfg.rewards
        assert 'clean_success' in cfg.metrics
        assert 'standing_success' in cfg.metrics
        assert cfg.rewards['clean_tuck'].weight == 2.
    assert 'front_fold' in dog27_backflip_fold_env_cfg().rewards
