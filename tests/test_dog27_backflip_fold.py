import math

import torch

from src.tasks.velocity.config.dog27.backflip.backflip_clearance_env_cfg import (
    dog27_backflip_clearance_env_cfg,
)
from src.tasks.velocity.config.dog27.backflip.backflip_fold_env_cfg import (
    RAMP_STEPS,
    dog27_backflip_fold_env_cfg,
    front_fold,
)


def test_fold_cue_requires_both_front_legs_and_fades_before_inversion():
    angles = torch.tensor([[-.9, .9, .5, -.5], [-.9, .1, .5, -.5], [-.9, .9, .9, -.9]])
    score = front_fold(angles, torch.zeros(3))
    assert score[0] > score[2] > score[1] == 0.
    assert (front_fold(angles, torch.full((3,), math.pi / 2)) == 0.).all()


def test_fold_starts_from_ground_with_original_launch_curriculum():
    for play in (False, True):
        cfg = dog27_backflip_fold_env_cfg(play=play)
        assert not cfg.commands['side_roll'].assisted_fraction
        assert not cfg.rewards['liftoff'].params['mature']
        assert cfg.rewards['rim_clearance'].params['ramp_steps'] == RAMP_STEPS
        assert {'calf_base', 'cross_FR', 'cross_FL'} <= {s.name for s in cfg.scene.sensors}
    assert dog27_backflip_clearance_env_cfg().rewards['liftoff'].params['mature']
