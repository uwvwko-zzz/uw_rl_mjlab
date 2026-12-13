"""One from-scratch run: adapt clearance pressure to demonstrated flip skill."""

import math
from dataclasses import dataclass, fields

import torch
from mjlab.managers import MetricsTermCfg, RewardTermCfg

from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .backflip_contact_env_cfg import dog27_backflip_contact_runner_cfg
from .backflip_fold_env_cfg import dog27_backflip_fold_env_cfg
from .side_flip_env_cfg import IDLE, SideFlipCommand, SideFlipCommandCfg, flip_term


def next_pressure(level, successes, attempts):
    # Hysteresis avoids switching objectives on one noisy batch.
    rate = successes / attempts.clamp_min(1)
    delta = torch.where(rate >= .60, .025, torch.where(rate < .35, -.05, 0.))
    return torch.where(attempts >= 64, (level + delta).clamp(0., 1.), level)


def self_contact(data):
    # Force and signed distance histories cover all physics substeps, including
    # contacts that vanish before the policy sees its next observation.
    return ((data.found > 0).flatten(1).any(1)
            | (data.dist_history < 0.).flatten(1).any(1)
            | (data.force_history != 0.).flatten(1).any(1))


def clean_finish(stable, touched, turn):
    return stable & ~touched & ((turn - math.tau).abs() <= math.radians(15.))


class CleanBackflipCommand(SideFlipCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.touched = torch.zeros_like(self.completed)
        self.pressure = torch.tensor(0. if cfg.automatic else 1., device=self.device)
        self.counts = torch.zeros(2, device=self.device)

    def reset(self, env_ids):
        self.touched[env_ids] = False
        return super().reset(env_ids)

    def trigger(self, env_ids):
        env_ids = env_ids[self.phase[env_ids] == IDLE]
        super().trigger(env_ids)
        self.touched[env_ids] = False

    def sample(self, legs, wheels):
        terms = super().sample(legs, wheels)
        if 'clean_success' in terms:
            return terms
        env = self._env
        active = self.standing_attempt
        stable = terms['success'] > 0.
        monitored = active & (~self.completed | stable)
        hit = monitored & self_contact(env.scene['backflip_self'].data)
        self.touched |= hit
        clean = clean_finish(stable, self.touched, self.landing_turn)
        if self.cfg.automatic:
            ended = active & (self.failed | stable)
            self.counts += torch.stack((stable.sum(), ended.sum()))
            if env.common_step_counter % 240 == 0:
                self.pressure.copy_(next_pressure(self.pressure, *self.counts.unbind()))
                self.counts.zero_()
        # Keep landing credit during exploration. At full pressure most of
        # the terminal return requires a clean revolution and stable recovery.
        terms['stable_finish'] = terms['success'] * (1. - .8 * self.pressure)
        terms['clean_finish'] = clean.float() * (6. + 16. * self.pressure) / env.step_dt
        terms['clean_success'] = clean.float()
        terms['attempt_self_hit'] = self.touched.float()
        terms['contact_duration'] = hit.float() * (.05 + .95 * self.pressure)
        terms['constraint_level'] = self.pressure.expand_as(self.rotation)
        return terms


@dataclass(kw_only=True)
class CleanBackflipCommandCfg(SideFlipCommandCfg):
    def build(self, env):
        return CleanBackflipCommand(self, env)


def adaptive_cost(env, base_func, **params):
    cmd = env.command_manager.get_term('side_roll')
    return base_func(env, **params) * (.05 + .95 * cmd.pressure)


def dog27_backflip_clean_env_cfg(play=False):
    cfg = dog27_backflip_fold_env_cfg(play=play)
    old = cfg.commands['side_roll']
    cfg.commands['side_roll'] = CleanBackflipCommandCfg(**{
        f.name: getattr(old, f.name) for f in fields(old) if f.init
    })
    for sensor in cfg.scene.sensors:
        if sensor.name == 'backflip_self':
            sensor.fields = ('found', 'force', 'dist')
    # Restore Contact's takeoff and airborne exploration incentives. Do not
    # prescribe calf timing or use progress as a reason to force a joint pose.
    del cfg.rewards['front_fold']
    cfg.rewards['clean_tuck'].weight = 2.
    cfg.rewards['self_impact'].weight = -10.
    for key in ('rim_clearance', 'leg_pair_impact', 'cross_leg_impact', 'calf_base_impact'):
        item = cfg.rewards[key]
        item.params = dict(item.params, base_func=item.func)
        item.func = adaptive_cost
    geometry = cfg.rewards['stand'].params
    del cfg.rewards['success']
    for name, weight in (('stable_finish', 15.), ('clean_finish', 1.), ('contact_duration', -12.)):
        cfg.rewards[name] = RewardTermCfg(func=flip_term, weight=weight,
                                          params={**geometry, 'name': name})
    for name in ('clean_success', 'attempt_self_hit', 'constraint_level'):
        cfg.metrics[name] = MetricsTermCfg(func=flip_term, reduce='max',
                                           params={**geometry, 'name': name})
    return cfg


def dog27_backflip_clean_runner_cfg():
    cfg = dog27_backflip_contact_runner_cfg()
    cfg.experiment_name = 'dog27_backflip_clean'
    return cfg


class CleanRunner(VelocityOnPolicyRunner):
    def save(self, path, infos=None):
        cmd = self.env.unwrapped.command_manager.get_term('side_roll')
        state = (cmd.pressure.item(), cmd.counts.tolist())
        super().save(path, {**(infos or {}), 'clean_curriculum': state})

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg, strict, map_location)
        if load_cfg is None and infos and 'clean_curriculum' in infos:
            cmd = self.env.unwrapped.command_manager.get_term('side_roll')
            level, counts = infos['clean_curriculum']
            cmd.pressure.fill_(level)
            cmd.counts.copy_(cmd.counts.new_tensor(counts))
        return infos
