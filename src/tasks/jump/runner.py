"""Checkpoint contract guard and paired ONNX exports for RunJump."""
from dataclasses import asdict
from pathlib import Path
import shutil
import json
import torch
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.rl.exporter_utils import attach_metadata_to_onnx,get_base_metadata
from src.assets.robots.dog27.jump import CONTRACT,OBS_NAMES,LEG_SCALE,SOFT_LIMIT


class JumpRunner(MjlabOnPolicyRunner):
    def save(self,path,infos=None):
        infos=dict(infos or {})
        term=self.env.unwrapped.command_manager.get_term('jump')
        infos['policy_contract']=CONTRACT
        from .mdp.rewards import REWARD_REVISION
        infos['reward_revision']=REWARD_REVISION
        infos['jump_curriculum']={'level':term.level,'counts':term.counts.cpu(),
            'successes':term.successes.cpu(),'requests':term.total_requests.cpu(),
            'liftoffs':term.total_liftoffs.cpu(),'success_total':term.total_successes.cpu(),
            'failures':term.total_failures.cpu(),'passes':term.passes,
            'totals':term.curriculum_totals.cpu()}
        super().save(path,infos)
        path=Path(path)
        self.export_policy_to_onnx(str(path.parent),path.stem.replace('model_','policy_')+'.onnx')
        shutil.copy2(path.with_name(path.stem.replace('model_','policy_')+'.onnx'),path.parent/'policy.onnx')

    def load(self,path,load_cfg=None,strict=True,map_location=None):
        saved=torch.load(path,map_location='cpu',weights_only=False)
        if (saved.get('infos') or {}).get('policy_contract') != CONTRACT:
            raise ValueError('Checkpoint is not dog27_standing_jump_distance_v3; matching 275 dimensions do not imply compatibility')
        infos=super().load(path,load_cfg,strict,map_location)
        state=(infos or {}).get('jump_curriculum')
        if state:
            term=self.env.unwrapped.command_manager.get_term('jump')
            term.level=state['level']
            term.passes=state.get('passes',0)
            if 'totals' in state:term.curriculum_totals.copy_(state['totals'].to(term.device))
            for name,key in [('counts','counts'),('successes','successes'),('total_requests','requests'),('total_liftoffs','liftoffs'),('total_successes','success_total'),('total_failures','failures')]:
                target=getattr(term,name);value=state[key].to(term.device)
                if name in ('counts','successes'):
                    # New distance levels append to the existing curriculum.
                    target.zero_();n=min(target.numel(),value.numel())
                    target[:n].copy_(value[:n])
                else:target.copy_(value)
        return infos

    def export_policy_to_onnx(self,path,filename='policy.onnx',verbose=False):
        super().export_policy_to_onnx(path,filename,verbose)
        env=self.env.unwrapped;t=env.command_manager.get_term('jump')
        metadata=get_base_metadata(env,'local')
        from .mdp.rewards import REWARD_REVISION
        metadata['reward_revision']=REWARD_REVISION
        metadata.update({'task':'Dog27-RunJump','policy_contract':CONTRACT,
            'jump_settings':json.dumps(asdict(t.cfg.settings),sort_keys=True),
            'leg_action_scale':LEG_SCALE,'wheel_action_scale':30.,'leg_kp':80.,'leg_kd':2.,'wheel_damping':2.,
            'distance_mode':'request_to_first_landing','source_task':'TPin3','soft_joint_limit_factor':SOFT_LIMIT,
            'action_leg_names':env.action_manager.get_term('joint_pos').target_names,
            'action_wheel_names':env.action_manager.get_term('wheel_vel').target_names})
        if ','.join(metadata['observation_names']) != ','.join(OBS_NAMES):
            raise ValueError('RunJump observation layout does not match the deployment contract')
        attach_metadata_to_onnx(str(Path(path)/filename),metadata)
