"""V9: calibrated, non-saturating posture cost at exact zero command only."""
import torch
from mjlab.envs.mdp.rewards import is_terminated as baseline_termination

from . import rewards as v3
from .zero_command import _zero


class ZeroPostureCost:
    """Normalize joint errors by a physical angular scale.

    Twice pseudo-Huber grows quadratically near default and linearly for
    large errors. Unlike an exponential bonus it never saturates; unlike
    an unbounded quadratic its far-field growth does not explode during
    exploration. Weight remains -1. Nonzero commands use V3 verbatim.
    """

    def __init__(self, cfg, env):
        asset_cfg = cfg.params['asset_cfg']
        _, names = env.scene[asset_cfg.name].find_joints(asset_cfg.joint_names)
        self.scales = torch.tensor(
            [.035 if ('_hip_roll_' in name or '_hip_yaw_' in name) else .05
             for name in names], device=env.device, dtype=torch.float32)

    def __call__(self, env, command_name, command_threshold=.1, asset_cfg=None):
        baseline = v3.stand_still(env, command_name, command_threshold, asset_cfg)
        data = env.scene[asset_cfg.name].data
        error = (data.joint_pos[:, asset_cfg.joint_ids]
                 - data.default_joint_pos[:, asset_cfg.joint_ids]) / self.scales
        squared = error.square()
        # Algebraically 2*(sqrt(1+x²)-1), stable for small x.
        cost = (2 * squared / (torch.sqrt(1 + squared) + 1)).mean(dim=-1)
        return torch.where(_zero(env, command_name), cost, baseline)


def is_terminated(env, command_name='twist'):
    """Keep balancing preferable to immediate falling under initial noise.

    Weight -200 and dt .02 give -16 per zero-command fall, -4 otherwise.
    The stronger posture cost failed this ordering at V8's -12 fall cost.
    """
    return baseline_termination(env) * torch.where(_zero(env, command_name), 4., 1.)
