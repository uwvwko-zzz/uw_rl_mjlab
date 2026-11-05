"""V8: keep the V3 quadratic posture cost, remove its duplicate zero bonus."""
import torch
from .rewards import variable_posture as V3Posture
from .zero_command import _zero


class WalkingPosture(V3Posture):
    def __call__(self, env, std_standing, std_walking, std_running, asset_cfg,
                 command_name, walking_threshold=.5, running_threshold=1.5):
        baseline = super().__call__(env, std_standing, std_walking, std_running,
                                    asset_cfg, command_name, walking_threshold,
                                    running_threshold)
        return torch.where(_zero(env, command_name), torch.zeros_like(baseline), baseline)
