import torch, numpy as np
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from dataclasses import asdict
from scripts.dog_27.search_side_flip import make_env, roll_momentum
from src.tasks.velocity.config.dog27.side_flip_env_cfg import dog27_side_flip_runner_cfg
from src.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.rl import RslRlVecEnvWrapper

e=make_env(12,'cuda:0',1206)
v=RslRlVecEnvWrapper(e,clip_actions=1.)
r=VelocityOnPolicyRunner(v,asdict(dog27_side_flip_runner_cfg()),device=e.device)
r.load('logs/rsl_rl/dog27_side_flip_v8/2026-12-07_13-27-52/model_499.pt',load_cfg={'actor':True},map_location=e.device)
policy=r.get_inference_policy(device=e.device)
term=e.command_manager.get_term('side_roll')
entity=e.scene['robot']; robot=entity.data
act=e.action_manager.get_term('joint_pos')
ids=torch.arange(e.num_envs,device=e.device)
knees=[i for i,n in enumerate(act.target_names) if '_calf_' in n]
# Absolute knee angles increase when the legs fold in their native sign conventions.
default=robot.default_joint_pos[:,act.target_ids]
left=[i for i,n in enumerate(act.target_names) if n in ('FL_calf_joint','RL_calf_joint')]
cases=((.20,False),)
all_traces=[]
def inertia_and_relative_momentum():
 mass=robot.model.body_mass[:,robot.indexing.body_ids,None]
 inertia=robot.model.body_inertia[:,robot.indexing.body_ids]
 pos=robot.body_com_pos_w
 r=pos-(mass*pos).sum(1,keepdim=True)/mass.sum(1,keepdim=True)
 quat=robot.body_com_quat_w
 axis=torch.zeros_like(pos[:,0]);axis[:,0]=1.
 axis=quat_apply(robot.root_link_quat_w,axis)
 def rigid_projection(w):
  w=w[:,None,:].expand_as(r)
  rot=quat_apply(quat,inertia*quat_apply_inverse(quat,w))
  orbital=torch.cross(r,mass*torch.cross(w,r,dim=-1),dim=-1)
  return ((rot+orbital).sum(1)*axis).sum(1)
 locked=rigid_projection(robot.root_link_ang_vel_w)
 return rigid_projection(axis),roll_momentum(robot)-locked,locked

with torch.inference_mode():
 for add_height, freeze_enabled in cases:
  obs,_=v.reset()
  for _ in range(350):obs,_,_,_=v.step(policy(obs))
  term.trigger(ids)
  lifted=torch.zeros_like(ids,dtype=torch.bool); hit=lifted.clone(); frozen=lifted.clone()
  held=torch.zeros_like(default)
  records=[]
  for step in range(115):
   angles=torch.rad2deg(term.rotation)
   air=(term.phase==2)&~hit&~term.failed
   if add_height:
    rows=ids[air&(angles>=240)&~lifted]
    if rows.numel():
     pose=torch.cat((robot.root_link_pos_w[rows].clone(),robot.root_link_quat_w[rows]),1)
     pose[:,2]+=add_height
     entity.write_root_link_pose_to_sim(pose,env_ids=rows)
     lifted[rows]=True
   action=policy(obs).clamp(-1.,1.)
   if freeze_enabled:
    new=air&(angles>=280)&~frozen
    held[new]=(act._safe_target[new]-default[new])/act.cfg.scale
    frozen|=new
    action=torch.where(frozen[:,None],held,action)
   obs,_,_,_=v.step(action)
   first=term._terms['touchdown']&~hit
   hit|=first
   spin=robot.root_link_ang_vel_b[:,0]
   position=robot.joint_pos[:,act.target_ids]
   target=act._safe_target
   records.append(torch.stack((
    torch.rad2deg(term.rotation),spin,roll_momentum(robot),
    position[:,knees].abs().mean(1),target[:,knees].abs().mean(1),
    position[:,left].abs().mean(1),target[:,left].abs().mean(1),
    first.float(), (air&~hit).float(),
    term._terms['standing_wheel_first'],lifted.float(),frozen.float(),*inertia_and_relative_momentum(),
   ),1))
  data=torch.stack(records).cpu().numpy()
  all_traces.append(data)
  eligible=data[:,:,10].any(0) if add_height else (data[:,:,0]>=240).any(0)
  contact=data[:,:,7].astype(bool)&eligible[None,:]
  print('CASE',add_height,freeze_enabled,'eligible',eligible.sum(),'contact',contact.sum(),
        'angle',data[:,:,0][contact].mean(),'max',data[:,:,0][contact].max(),
        'wheel',data[:,:,9][contact].sum(),flush=True)
  for angle in (250,270,280,290,300,310):
   active=(data[:,:,0]>=angle)&(data[:,:,8]>0)&eligible[None,:]
   has=active.any(0); first_frame=active.argmax(0)
   samples=data[first_frame[has],np.flatnonzero(has),:7]
   print('AT',angle,has.sum(),np.round(samples.mean(0),3).tolist() if has.any() else [],flush=True)
  cohort=eligible & ((data[:,:,0]>=290)&(data[:,:,8]>0)).any(0)
  for angle in (270,280,290):
   active=(data[:,:,0]>=angle)&(data[:,:,8]>0)&cohort[None,:]
   has=active.any(0)
   if has.any():
    samples=data[active.argmax(0)[has],np.flatnonzero(has),:7]
    print('PAIRED_AT',angle,has.sum(),np.round(samples.mean(0),3).tolist(),flush=True)
e.close()
np.savez_compressed('/tmp/dog27-roll-inertia.npz', traces=np.stack(all_traces),
 fields=['roll_deg','spin_rad_s','roll_momentum','mean_abs_knee','mean_abs_knee_target','mean_abs_left_knee','mean_abs_left_knee_target','touchdown','airborne','wheel_first','lifted','frozen','roll_inertia','relative_momentum','locked_momentum'],dt=.02)
