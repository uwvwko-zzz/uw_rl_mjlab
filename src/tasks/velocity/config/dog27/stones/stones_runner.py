"""CNN policy export with explicit camera/depth metadata."""
import json
from pathlib import Path
import onnx
from src.tasks.velocity.rl import VelocityOnPolicyRunner
from src.assets.robots.dog27.stones_vision import (
    VISION_CONTRACT,CAMERA_POS,CAMERA_WIDTH,CAMERA_HEIGHT,CAMERA_FOVY,DEPTH_NEAR,DEPTH_FAR,DEPTH_HISTORY_LAGS,camera_quat)


def vision_metadata():
    return dict(policy_contract=VISION_CONTRACT,depth_sensor='front_depth',
        depth_shape=json.dumps([1,1,CAMERA_HEIGHT,CAMERA_WIDTH]),camera_parent='base_link',
        camera_pos=json.dumps(CAMERA_POS),camera_quat=json.dumps(camera_quat()),
        camera_fovy=str(CAMERA_FOVY),depth_near=str(DEPTH_NEAR),depth_far=str(DEPTH_FAR),
        depth_processing='nonpositive/nonfinite->far;clip(near,far)/far;NCHW',
        actor_inputs='obs,depth')


class StonesVisionRunner(VelocityOnPolicyRunner):
    vision_contract = VISION_CONTRACT

    def vision_metadata_overrides(self):
        return {}

    def save(self,path,infos=None):
        super().save(path,infos)
        output=Path(path).parent/'policy.onnx'
        model=onnx.load(output)
        meta={x.key:x.value for x in model.metadata_props}
        meta.update(vision_metadata())
        meta["policy_contract"] = self.vision_contract
        meta.update(self.vision_metadata_overrides())
        depth=next(x for x in model.graph.input if x.name=='depth')
        channels=depth.type.tensor_type.shape.dim[1].dim_value
        lags=DEPTH_HISTORY_LAGS if channels==len(DEPTH_HISTORY_LAGS) else (0,)
        if channels!=len(lags):raise ValueError(f'Unexpected depth channels: {channels}')
        meta.update(depth_history_lags=json.dumps(lags),
                    depth_shape=json.dumps([1,channels,CAMERA_HEIGHT,CAMERA_WIDTH]))
        meta['checkpoint']=Path(path).name
        onnx.helper.set_model_props(model,meta);onnx.save(model,output)


class RcStonesStudentRunner(StonesVisionRunner):
    """RSL-RL online imitation: student acts, the frozen teacher labels its states."""
    def __init__(self, env, train_cfg, log_dir=None, device='cpu', **kwargs):
        import os
        from dataclasses import asdict
        from .stones_env_cfg import dog27_rc_stones_teacher_cfg
        cfg=dict(train_cfg)
        cfg['student']=cfg['actor']
        teacher=dog27_rc_stones_teacher_cfg()
        cfg['teacher']={k:v for k,v in asdict(teacher.actor).items() if not k.startswith(('cnn_', 'rnn_'))}
        cfg['obs_groups']={'student':('actor','depth'),'teacher':teacher.obs_groups['actor']}
        cfg['algorithm']={'class_name':'Distillation','learning_rate':3.e-4,
                          'gradient_length':8,'num_learning_epochs':1,'max_grad_norm':1.}
        super().__init__(env,cfg,log_dir,device,**kwargs)
        checkpoint=os.environ.get('DOG27_RC_STONES_TEACHER')
        if checkpoint:
            # Import the teacher's weights without inheriting its simulator clock.
            step=self.env.unwrapped.common_step_counter
            self.load(checkpoint,load_cfg={'teacher':True,'iteration':False},map_location=device)
            self.env.unwrapped.common_step_counter=step

        warm=os.environ.get('DOG27_RC_STONES_STUDENT_WARMSTART')
        if warm:
            import torch
            saved=torch.load(warm,map_location=device,weights_only=False)
            source=saved['student_state_dict']
            model=self.alg.get_policy()
            target=model.state_dict()
            expanded=[]
            for key,value in source.items():
                if key.startswith('distribution.'):
                    continue  # Keep the configured .05 exploration noise.
                dst=target[key]
                if value.shape==dst.shape:
                    target[key]=value
                elif (key.startswith('cnns.depth.') and value.ndim==dst.ndim==4
                      and value.shape[1]==1 and dst.shape[1]==len(DEPTH_HISTORY_LAGS)
                      and value.shape[0]==dst.shape[0] and value.shape[2:]==dst.shape[2:]):
                    replacement=torch.zeros_like(dst)
                    replacement[:,:1]=value
                    target[key]=replacement
                    expanded.append(key)
                else:
                    raise ValueError(f'Unexpected warm-start shape for {key}: {value.shape} -> {dst.shape}')
            if len(expanded)!=1 or set(source)!=set(target):
                raise ValueError('Expected a compatible single-depth Student checkpoint')
            model.load_state_dict(target,strict=True)
            if not self.alg.teacher_loaded:
                self.alg.load(saved,{'teacher':True,'iteration':False},strict=True)
            print(f'[INFO] Warm-started Student from {warm}; newest channel initialized, history starts at zero')

    def learn(self,*args,**kwargs):
        if not self.alg.teacher_loaded:
            raise RuntimeError('Set DOG27_RC_STONES_TEACHER to a trained RC stones teacher .pt')
        return super().learn(*args,**kwargs)
