import numpy as np
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from scripts.dog_27.search_backflip_tuck import TuckSearch, path_gap
from src.tasks.velocity.config.dog27.backflip.backflip_arc_env_cfg import (
    START, VIA, TUCK, TUCK_INERTIA, turn_estimate,
)


def test_arc_reference_matches_robot():
    search = TuckSearch()
    for pose in (START, VIA, TUCK):
        assert np.all(search.lo <= pose) and np.all(search.hi >= pose)
    inertia, gap, _ = search.evaluate(TUCK, full=True)
    assert search.data.ncon == 0 and gap >= .014
    assert abs(inertia - TUCK_INERTIA) < .0001
    for a, b in ((START, VIA), (VIA, TUCK)):
        assert path_gap(search, np.array(a), np.array(b), 101) > .010


def test_turn_proxy_favors_better_launch_and_handles_reverse():
    turns = turn_estimate(torch.tensor(.42), torch.tensor([1.57, 1.65, 1.65]),
                          torch.tensor([9.39, 7.86, -1.]), torch.tensor([1.13, 1.49, 1.49]))
    assert turns[0] > turns[1] > turns[2] == 0.


def test_arc_native_policy():
    task = 'Dog27-Backflip-Arc'
    assert not load_rl_cfg(task).resume
    for play in (True, False):
        cfg = load_env_cfg(task, play=play)
        assert cfg.commands['side_roll'].assisted_fraction == 0
        assert set(cfg.actions) == {'joint_pos'}
        assert cfg.rewards['arc_pose'].weight > 0
        assert 'clean_success' in cfg.metrics
        assert cfg.metrics['launch_pitch_deg'].reduce == 'sum'
