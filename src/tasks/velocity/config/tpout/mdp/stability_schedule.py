"""Global stability refinement only after directional locomotion is established."""
import torch
from src.tasks.velocity.mdp.rewards import body_angular_velocity_penalty
from .stairs import stair_mask


class locomotion_ready_stability:
    """One shared coefficient for every terrain and command, not a local mask.

    Start with the validated rewards. Increase the extra body-rate cost slowly
    only while both lateral directions (on/off stairs) and forward progress
    remain adequate. Back off when progress degrades. Episode resets must not
    reset this training-wide state.
    """
    def __init__(self, cfg, env):
        self.progress = torch.zeros(5, device=env.device)
        self.strength = torch.zeros((), device=env.device)

    def reset(self, env_ids=None):
        pass

    def __call__(self, env, command_name, asset_cfg,
                 warmup_steps=24000, ramp_steps=24000, ema_steps=250,
                 min_samples=8):
        c = env.command_manager.get_command(command_name)
        data = env.scene['robot'].data
        stairs = stair_mask(env)
        lateral = (c[:,0].abs()<1e-6) & (c[:,2].abs()<1e-6) & (c[:,1].abs()>=.15)
        upright = data.projected_gravity_b[:,2]<-.85
        # Failed/fallen samples count as zero, rather than disappearing.
        yprogress = (1.-(data.root_link_lin_vel_b[:,1]-c[:,1]).abs()/c[:,1].abs().clamp(min=.15)).clamp(0.,1.) * upright
        xprogress = (1.-(data.root_link_lin_vel_b[:,0]-c[:,0]).abs()/c[:,0].abs().clamp(min=.1)).clamp(0.,1.) * upright
        masks = [lateral & (c[:,1]>0) & ~stairs,
                 lateral & (c[:,1]<0) & ~stairs,
                 lateral & (c[:,1]>0) & stairs,
                 lateral & (c[:,1]<0) & stairs,
                 (c[:,0]>.2) & (c[:,1].abs()<1e-6) & (c[:,2].abs()<1e-6)]
        available = []
        for i,mask in enumerate(masks):
            count = mask.sum()
            sufficient = count >= min_samples
            value = ((xprogress if i==4 else yprogress)*mask).sum()/count.clamp(min=1)
            self.progress[i] = torch.where(sufficient,
                self.progress[i]+(value-self.progress[i])/ema_steps, self.progress[i])
            available.append(sufficient)
        enough = torch.stack(available).all()
        # Hysteresis avoids raising/lowering on small measurement fluctuations.
        ready = enough & (self.progress[:2]>=.5).all() & (self.progress[2:4]>=.2).all() & (self.progress[4]>=.7)
        degraded = ~enough | (self.progress[:2]<.4).any() | (self.progress[2:4]<.15).any() | (self.progress[4]<.6)
        if env.common_step_counter < warmup_steps:
            self.strength.zero_()
        else:
            change = torch.where(degraded, self.strength.new_tensor(-5./ramp_steps),
                     torch.where(ready, self.strength.new_tensor(1./ramp_steps), self.strength.new_tensor(0.)))
            self.strength.copy_((self.strength+change).clamp(0.,1.))
        log = env.extras.setdefault('log', {})
        log['Stability/refinement_strength'] = self.strength.clone()
        for i,name in enumerate(['left_nonstairs','right_nonstairs','left_stairs','right_stairs','forward']):
            log[f'Stability/{name}_progress'] = self.progress[i].clone()
        # The SAME strength multiplies every environment, including parked ones.
        return body_angular_velocity_penalty(env,asset_cfg) * self.strength
