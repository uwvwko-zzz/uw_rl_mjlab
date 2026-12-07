import torch
from dataclasses import asdict
from scripts.dog_27.search_side_flip import make_env
from src.tasks.velocity.config.dog27.side_flip_env_cfg import dog27_side_flip_runner_cfg
from src.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.rl import RslRlVecEnvWrapper

e=make_env(12,'cuda:0',1206)
v=RslRlVecEnvWrapper(e,clip_actions=1.)
r=VelocityOnPolicyRunner(v,asdict(dog27_side_flip_runner_cfg()),device=e.device)
r.load('logs/rsl_rl/dog27_side_flip_v8/2026-12-07_13-27-52/model_499.pt',load_cfg={'actor':True},map_location=e.device)
p=r.get_inference_policy(device=e.device)
t=e.command_manager.get_term('side_roll')
ent=e.scene['robot']; robot=ent.data
sensor=e.scene['nonwheel_ground_touch']
names=e.action_manager.get_term('joint_pos').target_names
ids=torch.arange(e.num_envs,device=e.device)
cases={'baseline':{},'height_6cm':{},'thigh_plus':{'FL_thigh_joint':.4,'RL_thigh_joint':.4},'thigh_minus':{'FL_thigh_joint':-.4,'RL_thigh_joint':-.4},'hip_plus':{'FL_hip_joint':.4,'RL_hip_joint':.4},'hip_minus':{'FL_hip_joint':-.4,'RL_hip_joint':-.4},'knee_tuck':{'FL_calf_joint':.4,'RL_calf_joint':-.4},'height_6cm_repeat':{},'baseline_repeat':{}}
with torch.inference_mode():
 for label, changes in cases.items():
  obs,_=v.reset()
  for _ in range(350):obs,_,_,_=v.step(p(obs))
  t.trigger(ids)
  active=torch.zeros(e.num_envs,dtype=torch.bool,device=e.device);hit=active.clone()
  angles=torch.full((e.num_envs,),float('nan'),device=e.device)
  elapsed=angles.clone(); trigger_angle=angles.clone(); impacts=angles.clone(); thigh=active.clone(); wheel=active.clone()
  for j in range(115):
   new=(t.phase==2)&~t.failed&~hit&~active&(t.rotation>=4.18879)
   active|=new
   trigger_angle[new]=torch.rad2deg(t.rotation[new])
   impacts[new]=j*e.step_dt
   if label.startswith('height') and new.any():
    rows=ids[new]
    pose=torch.cat((robot.root_link_pos_w[rows].clone(),robot.root_link_quat_w[rows]),1)
    pose[:,2]+=.06
    ent.write_root_link_pose_to_sim(pose,env_ids=rows)
   action=p(obs).clone()
   for joint, delta in changes.items():
    action[active&~hit,names.index(joint)]+=delta
   obs,_,_,_=v.step(action)
   first=t._terms['touchdown']&~hit
   mask=first&active
   angles[mask]=torch.rad2deg(t.landing_turn[mask])
   elapsed[mask]=(j+1)*e.step_dt-impacts[mask]
   body=(sensor.data.found>0)|(sensor.data.force_history.norm(dim=-1).amax(-1)>1.)
   left=[i for i,n in enumerate(sensor.primary_names) if n in ('FL_thigh','RL_thigh')]
   thigh|=mask&body[:,left].any(1)
   wheel|=mask&t._terms['standing_wheel_first'].bool()
   hit|=first
  print('RESULT',label,'eligible',int(active.sum()),'hit',int(angles.isfinite().sum()),'angles',angles.tolist(),'elapsed',elapsed.tolist(),'thigh',int(thigh.sum()),'wheel',int(wheel.sum()),'trigger',trigger_angle.tolist(),flush=True)
e.close()
