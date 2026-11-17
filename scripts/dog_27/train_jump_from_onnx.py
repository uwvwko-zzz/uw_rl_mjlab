"""Warm-start RunJump from an exported actor when its paired PT is unavailable.

The actor and inference normalizer are recovered exactly; critic, optimizer,
exploration std and curriculum counters are new. This is NOT a full resume.
"""
from pathlib import Path
import os,sys,argparse,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
os.environ.setdefault('MUJOCO_GL','egl')
from dataclasses import asdict
import numpy as np,torch,onnx,onnxruntime as ort
import src.tasks
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.os import dump_yaml
from src.tasks.jump.runner import JumpRunner
from src.assets.robots.dog27.jump import CONTRACT,OBS_NAMES


def import_actor(actor,path,count):
    model=onnx.load(str(path));meta={x.key:x.value for x in model.metadata_props}
    if meta.get('policy_contract')!=CONTRACT or meta.get('observation_names')!=','.join(OBS_NAMES):
        raise ValueError('ONNX does not match the RunJump observation contract')
    values={x.name:onnx.numpy_helper.to_array(x).copy() for x in model.graph.initializer}
    layers=[n for n in model.graph.node if n.op_type=='Gemm']
    if len(layers)!=4 or [n.op_type for n in model.graph.node].count('Elu')!=3:
        raise ValueError('Unsupported actor architecture')
    state=actor.state_dict()
    for i,node in enumerate(layers):
        for suffix,index in [('weight',1),('bias',2)]:
            name=f'mlp.{2*i}.{suffix}';value=torch.from_numpy(values[node.input[index]]).to(state[name])
            if value.shape!=state[name].shape:raise ValueError('Actor shape mismatch: '+name)
            state[name].copy_(value)
    sub=next(n for n in model.graph.node if n.op_type=='Sub')
    div=next(n for n in model.graph.node if n.op_type=='Div')
    mean=torch.from_numpy(values[sub.input[1]]).to(state['obs_normalizer._mean'])
    denominator=torch.from_numpy(values[div.input[1]]).to(mean)
    if not torch.isfinite(denominator).all() or (denominator<=0).any():raise ValueError('Invalid normalizer')
    std=(denominator-actor.obs_normalizer.eps).clamp_min(0.)
    state['obs_normalizer._mean'].copy_(mean);state['obs_normalizer._std'].copy_(std)
    state['obs_normalizer._var'].copy_(std.square())
    state['obs_normalizer.count'].fill_(count)
    actor.load_state_dict(state,strict=True)
    options=ort.SessionOptions();options.intra_op_num_threads=options.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    ref=actor.as_onnx(verbose=False).cpu().eval();errors=[]
    with torch.inference_mode():
        for seed in range(10):
            x=np.random.default_rng(seed).normal(0,.5,(1,275)).astype(np.float32)
            actual=ref(torch.from_numpy(x)).numpy();expected=session.run(None,{session.get_inputs()[0].name:x})[0]
            np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=2e-4)
            errors.append(float(abs(actual-expected).max()))
    return max(errors),meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('onnx',type=Path);p.add_argument('--num-envs',type=int,default=8192)
    p.add_argument('--source-iteration',type=int,default=4900);p.add_argument('--max-iterations',type=int,default=40000)
    p.add_argument('--warmup-iterations',type=int,default=50);p.add_argument('--initial-level',type=int,default=3)
    p.add_argument('--log-dir',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    if args.max_iterations<=args.source_iteration+args.warmup_iterations:p.error('No remaining PPO iterations')
    args.log_dir.mkdir(parents=True,exist_ok=True)
    cfg=load_env_cfg('Dog27-RunJump');cfg.scene.num_envs=args.num_envs;cfg.commands['jump'].initial_level=args.initial_level
    ac=load_rl_cfg('Dog27-RunJump');ac.actor.distribution_cfg['init_std']=.1
    provenance=dict(onnx=str(args.onnx.resolve()),sha256=hashlib.sha256(args.onnx.read_bytes()).hexdigest(),
        source_iteration=args.source_iteration,full_resume=False,new_critic=True,new_optimizer=True,
        initial_action_std=.1,initial_level=args.initial_level,critic_only_warmup=args.warmup_iterations,
        normalizer_count_estimate=args.source_iteration*8192*ac.num_steps_per_env)
    class Runner(JumpRunner):
        def save(self,path,infos=None):
            super().save(path,dict(infos or {},onnx_warmstart=provenance))
    env=ManagerBasedRlEnv(cfg,device=args.device)
    try:
        wrapper=RslRlVecEnvWrapper(env,clip_actions=ac.clip_actions)
        runner=Runner(wrapper,asdict(ac),log_dir=str(args.log_dir),device=args.device)
        actor=runner.alg.get_policy()
        error,meta=import_actor(actor,args.onnx,provenance['normalizer_count_estimate'])
        provenance['import_max_action_error']=error
        (args.log_dir/'onnx_warmstart.json').write_text(json.dumps(provenance,indent=2))
        dump_yaml(args.log_dir/'params/env.yaml',asdict(cfg));dump_yaml(args.log_dir/'params/agent.yaml',asdict(ac))
        print('ACTOR_IMPORT_VERIFIED',json.dumps(provenance),flush=True)
        runner.current_learning_iteration=args.source_iteration
        runner.save(str(args.log_dir/f'model_{args.source_iteration}.pt'))
        frozen={k:v.clone() for k,v in actor.state_dict().items()}
        for parameter in actor.parameters():parameter.requires_grad_(False)
        actor.obs_normalizer.until=0
        schedule=runner.alg.schedule;clipped=runner.alg.use_clipped_value_loss;learning_rate=runner.alg.learning_rate
        runner.alg.schedule='fixed';runner.alg.use_clipped_value_loss=False
        print('CRITIC_WARMUP_START',args.warmup_iterations,flush=True)
        runner.learn(num_learning_iterations=args.warmup_iterations,init_at_random_ep_len=True)
        for key,value in actor.state_dict().items():
            if not torch.equal(value,frozen[key]):raise RuntimeError('Actor changed during critic warmup: '+key)
        for parameter in actor.parameters():parameter.requires_grad_(True)
        actor.obs_normalizer.until=None
        runner.alg.schedule=schedule;runner.alg.use_clipped_value_loss=clipped;runner.alg.learning_rate=learning_rate
        for group in runner.alg.optimizer.param_groups:group['lr']=learning_rate
        runner.current_learning_iteration=args.source_iteration+args.warmup_iterations
        print('CRITIC_WARMUP_DONE_ACTOR_UNCHANGED',flush=True)
        runner.save(str(args.log_dir/f'model_{runner.current_learning_iteration}.pt'))
        runner.learn(num_learning_iterations=args.max_iterations-runner.current_learning_iteration,init_at_random_ep_len=False)
    finally:env.close()

if __name__=='__main__':main()
