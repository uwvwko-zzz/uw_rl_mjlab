"""Global torso stability, independent of terrain labels and velocity commands."""
import math
import torch


class vertical_velocity_oscillation:
    """Penalize vertical velocity fluctuations, retaining steady ascent/descent.

    A per-environment low-pass reference follows slow changes in vertical speed.
    This term does not penalize a constant world vertical velocity. Abrupt
    changes, including stair transitions, still incur a transient cost.
    """
    def __init__(self, cfg, env):
        self.reference = torch.zeros(env.num_envs, device=env.device)
        self.initialized = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.reference[ids] = 0.
        self.initialized[ids] = False

    def __call__(self, env, time_constant=.25):
        if time_constant <= 0:
            raise ValueError('time_constant must be positive')
        velocity = env.scene['robot'].data.root_link_lin_vel_w[:, 2]
        finite = torch.isfinite(velocity)
        value = torch.nan_to_num(velocity, nan=0., posinf=0., neginf=0.)
        valid = self.initialized & finite
        residual = torch.where(valid, value-self.reference, torch.zeros_like(value))
        alpha = 1.-math.exp(-env.step_dt/time_constant)
        self.reference[:] = torch.where(valid, self.reference+alpha*(value-self.reference), value)
        self.initialized[:] = finite
        cost = residual.square()
        log = env.extras.setdefault('log', {})
        log['Stability/vertical_fluctuation_rms'] = cost.mean().sqrt()
        log['Stability/vertical_speed_reference_mean'] = self.reference.mean()
        omega = env.scene['robot'].data.root_link_ang_vel_b
        log['Stability/roll_rate_rms'] = omega[:,0].square().mean().sqrt()
        log['Stability/pitch_rate_rms'] = omega[:,1].square().mean().sqrt()
        return cost
