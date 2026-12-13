"""Train an idle expert while keeping the Arc flip policy and its statistics fixed."""
from dataclasses import dataclass, fields

import torch
from torch import nn
from rsl_rl.models.mlp_model import MLPModel
from mjlab.managers import MetricsTermCfg, RewardTermCfg

from .backflip_arc_env_cfg import dog27_backflip_arc_env_cfg, dog27_backflip_arc_runner_cfg
from .backflip_clean_env_cfg import CleanBackflipCommand, CleanBackflipCommandCfg, CleanRunner
from ..side_flip.side_flip_env_cfg import IDLE, LAND


class ArcExperts(nn.Module):
    def __init__(self, normalizer, flip):
        super().__init__()
        self.norm = normalizer.requires_grad_(False)
        self.flip = flip.requires_grad_(False)
        # Proprioception only. Do not feed idle actions back into the idle network.
        self.idle = nn.Sequential(nn.Linear(170, 128), nn.ELU(), nn.Linear(128, 64),
                                  nn.ELU(), nn.Linear(64, 12))
        nn.init.zeros_(self.idle[-1].weight)
        nn.init.zeros_(self.idle[-1].bias)

    def forward(self, raw):
        # Arc packs history by term. The last five values are the latest command.
        active = raw[..., -5:-4] > .5
        obs = self.norm(raw)
        idle = .24 * torch.tanh(self.idle(obs[..., :170]))
        return torch.where(active, self.flip(obs), idle)


class ArcIdleActor(MLPModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.obs_dim != 255 or not self.obs_normalization:
            raise ValueError('ArcIdle requires the normalized Arc 255-D observation')
        self.mlp = ArcExperts(self.obs_normalizer, self.mlp)
        self.obs_normalizer = nn.Identity()
        self.obs_normalization = False
        # The old exploration std reaches 0.94. Do not use it for standing.
        self.distribution.requires_grad_(False)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if 'mlp.0.weight' in state_dict:
            # Original Arc checkpoint. Retain the small exploration std and new idle head.
            migrated = {k: v for k, v in self.state_dict().items()
                        if k.startswith(('mlp.idle.', 'distribution.'))}
            for key, value in state_dict.items():
                if key.startswith('mlp.'):
                    migrated['mlp.flip.' + key[4:]] = value
                elif key.startswith('obs_normalizer.'):
                    migrated['mlp.norm.' + key.removeprefix('obs_normalizer.')] = value
            state_dict = migrated
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


class ArcIdleCommand(CleanBackflipCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.hold_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self.holding = torch.zeros_like(self.completed)

    def reset(self, env_ids):
        self.holding[env_ids] = False
        return super().reset(env_ids)

    def _update_command(self, env_ids=None):
        # Return control to the idle expert as soon as the existing stable
        # landing criterion is met, without waiting for the 3 s command timeout.
        ids = slice(None) if env_ids is None else env_ids
        done = self.completed[ids] & (self.phase[ids] == LAND)
        self.start_step[ids] = torch.where(done, -1, self.start_step[ids])
        super()._update_command(env_ids)

    def sample(self, legs, wheels):
        terms = super().sample(legs, wheels)
        if 'hold_cost' in terms:
            return terms
        env = self._env
        robot = env.scene['robot'].data
        action = env.action_manager.get_term('joint_pos')
        idle = self.phase == IDLE
        xy = robot.root_link_pos_w[:, :2]
        self.hold_xy.copy_(torch.where((idle & ~self.holding)[:, None], xy, self.hold_xy))
        drift = (xy - self.hold_xy).norm(dim=1)
        default = robot.default_joint_pos[:, action.target_ids]
        err = (robot.joint_pos[:, action.target_ids] - default).abs()
        target = (action.target_position - default).abs()
        jump = action.target_velocity.abs().amax(1) * env.step_dt
        # Ignore the first sample across reset/landing for slew cost only.
        delta = torch.where(self.holding, jump, 0.)
        self.holding.copy_(idle)
        peak = err.amax(1)
        speed = robot.root_link_lin_vel_w.norm(dim=1)
        terms['hold_cost'] = idle * (
            torch.log1p((drift / .04).square()) +
            .5 * torch.log1p((peak / .08).square()) +
            .25 * (target / .08).square().mean(1).clamp_max(4.) +
            .2 * torch.log1p((delta / .04).square()))
        quiet = idle & (speed < .03) & (peak < .10) & (drift < .05)
        terms['hold_quiet'] = quiet.float()
        terms['hold_active'] = idle.float()
        terms['hold_drift_m'] = drift * idle
        terms['hold_peak_error_rad'] = peak * idle
        terms['hold_target_step_rad'] = delta * idle
        terms['hold_speed_m_s'] = speed * idle
        terms['hold_after_flip'] = (idle & self.completed).float()
        terms['hold_quiet_after_flip'] = (quiet & self.completed).float()
        return terms


@dataclass(kw_only=True)
class ArcIdleCommandCfg(CleanBackflipCommandCfg):
    def build(self, env):
        return ArcIdleCommand(self, env)


def dog27_backflip_arc_idle_env_cfg(play=False):
    cfg = dog27_backflip_arc_env_cfg(play=play)
    old = cfg.commands['side_roll']
    cmd = ArcIdleCommandCfg(**{f.name: getattr(old, f.name) for f in fields(old) if f.init})
    cfg.commands['side_roll'] = cmd
    cmd.idle_episode_fraction = .30
    cmd.long_wait_fraction = .30
    cmd.max_idle_s = 6.
    cmd.resampling_time_range = (30., 30.)
    if not play:
        cfg.episode_length_s = 12.
        del cfg.terminations['flip_completed']
    # LAND is no longer the final phase of a successful episode.
    cfg.metrics['standing_landing'].reduce = 'max'
    cfg.metrics['standing_success'].reduce = 'max'
    stand = cfg.rewards['stand']
    for name, weight in (('hold_cost', -1.), ('hold_quiet', 1.)):
        cfg.rewards[name] = RewardTermCfg(func=stand.func, weight=weight,
                                          params={**stand.params, 'name': name})
    for name in ('hold_active', 'hold_quiet', 'hold_after_flip', 'hold_quiet_after_flip',
                 'hold_drift_m', 'hold_peak_error_rad', 'hold_target_step_rad', 'hold_speed_m_s'):
        cfg.metrics[name] = MetricsTermCfg(func=stand.func, params={**stand.params, 'name': name},
                                           reduce='max' if name.endswith(('_rad', '_m')) else 'mean')
    return cfg


def dog27_backflip_arc_idle_runner_cfg():
    cfg = dog27_backflip_arc_runner_cfg()
    cfg.experiment_name = 'dog27_backflip_arc_idle'
    cfg.actor.class_name = __name__ + ':ArcIdleActor'
    cfg.actor.distribution_cfg['init_std'] = .05
    cfg.algorithm.learning_rate = 5.e-5
    cfg.algorithm.schedule = 'fixed'
    cfg.algorithm.entropy_coef = 0.
    cfg.max_iterations = 600
    cfg.save_interval = 50
    return cfg


class ArcIdleRunner(CleanRunner):
    _initialized = False

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg, strict, map_location)
        if load_cfg is None or load_cfg.get('actor'):
            self._initialized = True
        if load_cfg and infos and 'clean_curriculum' in infos:
            cmd = self.env.unwrapped.command_manager.get_term('side_roll')
            cmd.pressure.fill_(infos['clean_curriculum'][0])
        return infos

    def learn(self, *args, **kwargs):
        if not self._initialized:
            raise ValueError('Arc-Idle needs --init-checkpoint with Arc model_4500.pt or --agent.resume')
        return super().learn(*args, **kwargs)
