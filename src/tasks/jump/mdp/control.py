"""TPin3 zero-target wheel brake, applied AFTER command latency."""
from dataclasses import dataclass,replace
import torch
from mjlab.actuator import DcMotorActuator,DcMotorActuatorCfg
from mjlab.envs import mdp


class BrakedWheelActuator(DcMotorActuator):
    stop_mask=None
    def compute(self,cmd):
        # Custom compute deliberately bypasses actuator fusion. mjlab has
        # already delayed cmd targets; stop damping must override that delay.
        if self.stop_mask is not None:
            stop=self.stop_mask()[:,None]
            cmd=replace(cmd,velocity_target=torch.where(stop,0.,cmd.velocity_target),
                        effort_target=torch.where(stop,0.,cmd.effort_target))
        return super().compute(cmd)


@dataclass(kw_only=True)
class BrakedWheelActuatorCfg(DcMotorActuatorCfg):
    def build(self,entity,target_ids,target_names):
        return BrakedWheelActuator(self,entity,target_ids,target_names)


def push_grounded(env,env_ids,velocity_range):
    # User-requested robustness; do not add an arbitrary flight impulse.
    if env_ids is None:env_ids=torch.arange(env.num_envs,device=env.device)
    t=env.command_manager.get_term('jump');m=t.machine
    grounded=~t.pending[env_ids]&~m.busy[env_ids]&~m.mid_air[env_ids]&(m.input_height[env_ids]<m.settings.trigger_height)&~m.was_in_flight[env_ids]
    ids=env_ids[grounded]
    if len(ids):mdp.push_by_setting_velocity(env,ids,velocity_range=velocity_range)
