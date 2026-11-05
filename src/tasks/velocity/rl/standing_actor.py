"""Command-aware exploration, with the same 98 -> 29 deterministic policy API."""
import torch
from torch.distributions import Normal
from rsl_rl.models import MLPModel
from rsl_rl.modules.distribution import GaussianDistribution
from rsl_rl.utils import unpad_trajectories


class StandingGaussian(GaussianDistribution):
    def __init__(self, output_dim, init_std=.5, std_type='log'):
        super().__init__(output_dim, init_std=init_std, std_type=std_type)
        self.standing = None

    def update(self, mlp_output):
        super().update(mlp_output)
        if self.standing is None:
            raise RuntimeError('StandingGaussian requires a command-aware actor')
        # Scale the actual distribution, not sampled actions: PPO sampling,
        # likelihood, entropy and KL must all use the same standard deviation.
        factor = torch.where(self.standing, .15, 1.).unsqueeze(-1)
        std = self.std.clamp(min=.05, max=.6) * factor
        self._distribution = Normal(mlp_output, std)


class StandingActor(MLPModel):
    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        if stochastic_output:
            raw = unpad_trajectories(obs, masks) if masks is not None else obs
            raw = torch.cat([raw[name] for name in self.obs_groups], dim=-1)
            if raw.shape[-1] != 98:
                raise ValueError('StandingActor expects AllTest6 actor observations (98)')
            # Raw, unnormalized command follows gyro and projected gravity.
            command = raw[..., 6:9]
            self.distribution.standing = (command[..., :2].norm(dim=-1) + command[..., 2].abs()) <= .1
        return super().forward(obs, masks, hidden_state, stochastic_output)
