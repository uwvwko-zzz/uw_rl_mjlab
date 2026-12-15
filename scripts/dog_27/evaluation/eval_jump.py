"""Deterministic flat RunJump checkpoint evaluation (all requests are counted).

Run once: python scripts/dog_27/evaluation/eval_jump.py model_1000.pt --attempts 5
Watch saves: python scripts/dog_27/evaluation/eval_jump.py RUN_DIR --watch --every 500
"""
from pathlib import Path
import os,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('MUJOCO_GL','egl')
import argparse
from dataclasses import asdict
import json,time
import numpy as np
import torch
import src.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg,load_runner_cls
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper


def evaluate(checkpoint,attempts=5,heights=(.7,),distances=(0.,.15,.36),device='cuda:0',velocities=(0.,),stop_seconds=20.):
    from src.assets.robots.dog27.jump import CONTRACT,JumpSettings
    limits=JumpSettings()
    if any(not np.isfinite(d) or d<0 or d>limits.max_distance for d in distances):raise ValueError('Distance must be within 0..1.2 m')
    if any(not np.isfinite(h) or h<limits.trigger_height or h>limits.max_height for h in heights):raise ValueError('Height must be within 0.62..1 m')
    cfg=load_env_cfg('Dog27-RunJump',play=True);cfg.scene.num_envs=1
    env=ManagerBasedRlEnv(cfg,device=device)
    try:
        ac=load_rl_cfg('Dog27-RunJump');wrapper=RslRlVecEnvWrapper(env,clip_actions=ac.clip_actions)
        runner=load_runner_cls('Dog27-RunJump')(wrapper,asdict(ac),device=device)
        runner.load(str(checkpoint),load_cfg={'actor':True},strict=True,map_location=device)
        policy=runner.get_inference_policy(device=device)
        term=env.command_manager.get_term('jump');records=[]
        with torch.inference_mode():
            obs,_=env.reset();term.set_manual();stop=[];stop_resets=0
            for i in range(50+max(1,round(stop_seconds/env.step_dt))):
                obs,_,done,trunc,_=env.step(policy(obs))
                stop_resets+=int((done|trunc).sum())
                if i>=50:
                    d=env.scene['robot'].data
                    pose=(d.joint_pos[0,term._leg_ids]-d.default_joint_pos[0,term._leg_ids]).square().mean().sqrt()
                    stop.append([float(d.root_link_lin_vel_b[0,:2].norm()),float(d.root_link_ang_vel_b[0,2].abs()),float(d.joint_vel[0,term.wheel_ids].square().mean().sqrt()),float(pose)])
            for height in heights:
                for distance in distances:
                    for vx in velocities:
                        for trial in range(attempts):
                            obs,_=env.reset();term.set_manual((vx,0.,0.))
                            warmup_resets=0
                            for _ in range(50):
                                obs,_,done,trunc,_=env.step(policy(obs));warmup_resets+=int((done|trunc).sum())
                            accepted=bool(term.request_jump(height,distance)[0])
                            row={'height_target':height,'distance_target':distance,'velocity_target':vx,
                                 'trial':trial,'accepted':accepted,'liftoff':False,'landed':False,'success':False,
                                 'reason':'busy','warmup_resets':warmup_resets}
                            if accepted:
                                terminated=False;jump_success=False;completed=False
                                obs=env.observation_manager.compute(update_history=True)
                                for _ in range(round(5./env.step_dt)):
                                    obs,_,done,trunc,info=env.step(policy(obs))
                                    snapshot=info['jump_snapshot']
                                    row['liftoff']|=bool(snapshot['liftoff'][0])
                                    if bool(snapshot['landing'][0]):
                                        row['landed']=True
                                        row.update(apex=float(snapshot['apex'][0]),distance=float(snapshot['distance'][0]),
                                            lateral=float(snapshot['lateral'][0]),touchdown_stable=bool(snapshot['touchdown_stable'][0]),
                                            landing_ok=bool(snapshot['landing_ok'][0]))
                                    jump_success|=bool(snapshot['success'][0])
                                    completed|=bool(snapshot['complete'][0])
                                    if bool((done|trunc)[0]):terminated=True;break
                                d=env.scene['robot'].data
                                row['post_jump_linear_speed']=float(d.root_link_lin_vel_b[0,:2].norm())
                                row['post_jump_wheel_rms']=float(d.joint_vel[0,term.wheel_ids].square().mean().sqrt())
                                row['success']=jump_success and not terminated
                                row['reason']=('termination' if terminated else 'success' if row['success'] else
                                    'no_takeoff' if not row['liftoff'] else 'no_landing' if not row['landed'] else
                                    'height_distance_or_touchdown_error' if not row.get('landing_ok') else 'recovery_failed')
                                row['recovery_completed']=completed
                            records.append(row);print('EVAL',row,flush=True)
        stop=np.array(stop);landed=[r for r in records if r.get('landed')]
        return {'checkpoint':str(Path(checkpoint).resolve()),'policy_contract':CONTRACT,'requests':len(records),
                'success_rate':sum(r['success'] for r in records)/max(len(records),1),
                'liftoff_rate':sum(r['liftoff'] for r in records)/max(len(records),1),
                'height_error_mean':float(np.mean([abs(r['apex']-r['height_target']) for r in landed])) if landed else None,
                'distance_error_mean':float(np.mean([abs(r['distance']-r['distance_target']) for r in landed])) if landed else None,
                'stop_resets':stop_resets,'stop_linear_speed':float(stop[:,0].mean()),
                'stop_yaw_speed':float(stop[:,1].mean()),'stop_wheel_rms_mean':float(stop[:,2].mean()),
                'stop_default_pose_rms':float(stop[:,3].mean()),'trials':records}
    finally:env.close()


def save_report(checkpoint,result,output=None):
    checkpoint=Path(checkpoint)
    target=Path(output) if output else checkpoint.with_suffix('.eval.json')
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    # Fixed evaluation grids are required for meaningful best-model comparison.
    best_path=target.parent/'runjump_best.json'
    best=json.loads(best_path.read_text()) if best_path.exists() else {}
    grid=sorted({(r['height_target'],r['distance_target'],r.get('velocity_target',0.)) for r in result['trials']})
    entry={'checkpoint':str(checkpoint.resolve()),'report':str(target.resolve()),
           'grid':grid,'success_rate':result['success_rate'],'stop_resets':result['stop_resets'],
           'stop_linear_speed':result['stop_linear_speed']}
    for key,score in [('best_jump',result['success_rate']),('best_stop',-result['stop_linear_speed']-10*result['stop_resets'])]:
        old=best.get(key)
        if old is None or old.get('grid')!=[list(x) for x in grid] or score>old['score']:
            best[key]={**entry,'score':score}
    best_path.write_text(json.dumps(best,ensure_ascii=False,indent=2)+'\n')
    print('REPORT',target,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--attempts',type=int,default=5)
    p.add_argument('--height',type=float,nargs='+',default=[.70])
    p.add_argument('--distance',type=float,nargs='+',default=[0.,.15,.36])
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--velocity',type=float,nargs='+',default=[0.])
    p.add_argument('--stop-seconds',type=float,default=20.)
    p.add_argument('--output',type=Path)
    p.add_argument('--watch',action='store_true')
    p.add_argument('--every',type=int,default=500)
    args=p.parse_args()
    if args.attempts<1 or args.every<1:p.error('attempts/every must be positive')
    if not args.watch:
        result=evaluate(args.checkpoint,args.attempts,args.height,args.distance,args.device,args.velocity,args.stop_seconds)
        save_report(args.checkpoint,result,args.output)
        print(json.dumps({k:v for k,v in result.items() if k!='trials'},indent=2));return
    if not args.checkpoint.is_dir():p.error('--watch requires a run directory')
    try:
        while True:
            candidates=[]
            for path in args.checkpoint.glob('model_*.pt'):
                number=int(path.stem.split('_')[-1])
                if number and number%args.every==0 and not path.with_suffix('.eval.json').exists() and time.time()-path.stat().st_mtime>5:
                    candidates.append((number,path))
            if candidates:
                _,path=max(candidates)
                result=evaluate(path,args.attempts,args.height,args.distance,args.device,args.velocity,args.stop_seconds)
                save_report(path,result)
            else:time.sleep(5)
    except KeyboardInterrupt:pass

if __name__=='__main__':main()
