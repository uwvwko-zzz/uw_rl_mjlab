"""Dog27-RunJump ONNX adapter and flat-ground browser demo."""
from pathlib import Path
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
os.environ.setdefault('MUJOCO_GL','egl')
import argparse
import json
import time
from dataclasses import replace
import numpy as np
from runtime_control import ActionSpec,ParameterSpec
from sim2sim.dog27 import player as shared
from src.assets.robots.dog27.jump import (JumpMachine,JumpSettings,CONTRACT,OBS_NAMES,
    OBS_SIZE,LEG_SCALE,SOFT_LIMIT,WHEEL_LIMIT)


def validate_metadata(meta):
    if meta.get('policy_contract')!=CONTRACT or meta.get('observation_names')!=','.join(OBS_NAMES):
        raise ValueError('Expected dog27_standing_jump_distance_v3 observation contract, not the ordinary 275-dimensional policy')
    lengths=np.fromstring(meta.get('observation_terms_history_length',''),sep=',')
    scales=np.fromstring(meta.get('observation_terms_scale',''),sep=',')
    if len(lengths)!=9 or not np.all(lengths==5):raise ValueError('RunJump requires five frames per term')
    if len(scales)!=9 or not np.allclose(scales,[1,1,1,1,1,1,1,2,1]):raise ValueError('RunJump observation scaling mismatch')
    p=shared.robot_profile()
    if meta.get('action_leg_names','').split(',')!=list(p.action_leg_joints):raise ValueError('Leg action order mismatch')
    if meta.get('action_wheel_names','').split(',')!=list(p.action_wheel_joints):raise ValueError('Wheel action order mismatch')
    names=meta.get('joint_names','').split(',')
    defaults=dict(zip(names,np.fromstring(meta.get('default_joint_pos',''),sep=',')))
    if not np.allclose([defaults.get(n,np.nan) for n in p.leg_joints],p.default_q,atol=.00051):raise ValueError('Standing reference mismatch')
    if not np.isclose(float(meta.get('leg_action_scale','nan')),LEG_SCALE) or not np.isclose(float(meta.get('soft_joint_limit_factor','nan')),SOFT_LIMIT):raise ValueError('RunJump action limit contract mismatch')
    for name,value in [('wheel_action_scale',30.),('leg_kp',80.),('leg_kd',2.),('wheel_damping',2.)]:
        if not np.isclose(float(meta.get(name,'nan')),value):raise ValueError('Dog27 control parameter mismatch: '+name)
    if meta.get('distance_mode')!='request_to_first_landing':raise ValueError('Expected request-to-first-landing distance contract')
    settings=json.loads(meta['jump_settings'])
    # Older v3 ONNX files store this removed hard touchdown threshold.
    # Obsolete impact and continuous-stop thresholds are ignored for old v3 models.
    for legacy in ('landing_vertical_speed_limit','recovery_timeout','recovery_tilt_limit',
                   'recovery_vertical_speed_limit','stop_speed_limit','stop_yaw_rate_limit','start_speed_limit'):
        settings.pop(legacy,None)
    # GUI command limits may expand beyond the training range of an old model.
    limits=JumpSettings()
    settings.update(max_height=limits.max_height,max_distance=limits.max_distance)
    return JumpSettings(**settings)


class RunJumpObservation:
    names=OBS_NAMES
    def __init__(self,owner):
        self.owner=owner
        self.history={name:shared.History() for name in self.names}
    def reset(self):
        for h in self.history.values():h.clear()
    def build(self,*,ang,quat,command,elapsed,leg_pos,leg_vel,wheel_vel,action):
        cmd=self.owner.machine.command[0]
        terms=(ang,shared.inverse_rotate(quat,np.array([0.,0.,-1.])),command,
               leg_pos-self.owner.profile.default_q,leg_vel,wheel_vel,action,[2*cmd[3]],[cmd[4]])
        obs=np.concatenate([self.history[name].push(value) for name,value in zip(self.names,terms)]).astype(np.float32)
        if obs.shape!=(275,) or not np.isfinite(obs).all():raise FloatingPointError('Invalid RunJump observation')
        return obs[None]


class RunJumpPlayer(shared.Player):
    def __init__(self,model,policy,spawn):
        opts=shared.ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
        session=shared.ort.InferenceSession(str(policy),sess_options=opts,providers=['CPUExecutionProvider'])
        settings=validate_metadata(session.get_modelmeta().custom_metadata_map)
        inp,out=session.get_inputs()[0],session.get_outputs()[0]
        if inp.shape!=[1,275] or out.shape!=[1,16]:raise ValueError('Expected [1,275] -> [1,16]')
        self.machine=JumpMachine(1,settings=settings)
        super().__init__(model,None,spawn,replace(shared.robot_profile(),leg_scale=LEG_SCALE))
        self.session,self.input_name,self.output_name=session,inp.name,out.name
        self.obs=RunJumpObservation(self)
        joints=[model.joint(n).id for n in self.profile.action_leg_joints]
        limits=model.jnt_range[joints];middle=limits.mean(-1);half=SOFT_LIMIT*np.diff(limits,axis=-1)[:,0]/2
        self.soft_min,self.soft_max=middle-half,middle+half
        self.wheel_geom=[model.geom(n).id for n in self.profile.wheel_geoms]
        robot_bodies=set()
        for b in range(model.nbody):
            current=b
            while current:
                if current==self.base_id:robot_bodies.add(b);break
                current=model.body_parentid[current]
        self.robot_geoms={g for g in range(model.ngeom) if model.geom_bodyid[g] in robot_bodies}
    def reset(self):
        super().reset()
        self.machine.reset(self.machine.indices())
    def leg_target(self,action):
        return np.clip(self.profile.action_default_q+LEG_SCALE*action[:12],self.soft_min,self.soft_max)
    def request_jump(self,height,distance):
        q=self.data.qpos[3:7];yaw=np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
        return bool(self.machine.trigger(height,distance,yaw,position=self.data.qpos[None,:3],dt=shared.POLICY_DT,start_velocity=self.data.qvel[None,:3])[0])
    def wheel_target(self, delayed):
        return np.zeros_like(delayed) if self.machine.wheel_brake[0] else delayed
    def contacts(self):
        result=np.zeros((1,4),dtype=bool)
        body_forces=np.zeros((self.model.nbody,3))
        for index,contact in enumerate(self.data.contact):
            a,b=map(int,contact.geom)
            if (a in self.robot_geoms)==(b in self.robot_geoms):continue
            robot_geom=a if a in self.robot_geoms else b
            force=np.zeros(6)
            shared.mujoco.mj_contactForce(self.model,self.data,index,force)
            world=contact.frame.reshape(3,3).T@force[:3]
            body_forces[self.model.geom_bodyid[robot_geom]]+=(-world if robot_geom==a else world)
            if abs(world[2])>1.:
                for slot,geom in enumerate(self.wheel_geom):
                    if robot_geom==geom:result[0,slot]=True
        fatal=[self.base_id]+[self.model.body(f'{leg}_{part}').id
            for leg in ('FR','FL','RR','RL') for part in ('hip','thigh')]
        self.illegal_contact=bool((np.linalg.norm(body_forces[fatal],axis=-1)>1.).any())
        return result
    def step(self,command,runtime=None,state=None):
        self.machine.rolling[0]=command
        effective=self.machine.command[0,:3]
        super().step(effective,runtime,state)
        q=self.data.qpos[3:7];yaw=np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
        gravity=shared.inverse_rotate(q,np.array([0.,0.,-1.]))
        self.machine.advance(shared.POLICY_DT,self.data.qpos[None,:3],np.array([yaw]),self.contacts(),
                             self.data.qvel[None,2],np.array([np.linalg.norm(gravity[:2])]),
                             linear_velocity=self.data.qvel[None,:3],
                             roll_pitch_rate=np.array([np.linalg.norm(self.data.qvel[3:5])]),
                             yaw_rate=self.data.qvel[None,5])
        self.machine.fail(np.array([np.linalg.norm(gravity[:2])>.70 or self.data.qpos[2]<.30 or self.illegal_contact]))
        self.machine.after_reward()



def request_distance_jump(player,height,distance,velocity):
    """Pass the actual distance parameter; do not synthesize locomotion commands."""
    if player.machine.busy[0]:return False
    old=player.machine.rolling[0].copy()
    player.machine.rolling[0]=np.asarray(velocity,dtype=np.float32)
    try:accepted=player.request_jump(height,distance)
    except Exception:
        player.machine.rolling[0]=old
        raise
    if not accepted:player.machine.rolling[0]=old
    return accepted


JUMP_STATUS_UI = r'''<section style="margin:12px 0"><h2>跳跃状态</h2>
<p id="jump-policy-label"></p><p id="jump-phase-label"></p><p id="jump-target-label"></p>
<p id="jump-result-label"></p><p id="jump-message-label"></p>
<p class="keys">J：单次跳跃；W/S：前后；Q/E：转向。目标高度是相对地面的机身最高高度，距离是起跳请求时位置到首次落地位置的前向位移；0为原地跳。无移动指令时，落地后停车。</p></section>
<script>
async function refreshJumpStatus(){try{
 const v=(await fetch('/api/state').then(r=>r.json())).runjump_status;if(!v)return;
 document.getElementById('jump-policy-label').textContent='模型：'+v.policy;
 document.getElementById('jump-phase-label').textContent='阶段：'+v.phase+' | '+(v.ready?'可接收跳跃指令':'跳跃指令执行中');
 document.getElementById('jump-target-label').textContent='锁存目标：高度 '+v.height+' m，首次落地目标距离 '+v.distance+' m';
 document.getElementById('jump-result-label').textContent='实际：机身高度 '+v.body_height+' m，最高高度 '+v.apex+' m，请求至首次落地位移 '+v.actual_distance+' m';
 document.getElementById('jump-message-label').textContent=v.message;
}catch(e){}}
refreshJumpStatus();setInterval(refreshJumpStatus,150);
</script>'''


def player_status(player,message,policy):
    m=player.machine
    return {'policy':str(policy),'phase':('站立 / 滚动','起跳请求','腾空','落地恢复')[int(m.stage[0])],
        'ready':bool(not m.busy[0]),
        'height':round(float(m.target_height[0]),3),'distance':round(float(m.target_distance[0]),3),
        'body_height':round(float(player.data.qpos[2]),3),'apex':round(float(m.apex[0]),3),
        'actual_distance':round(float(m.distance[0]),3),
'message':message}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy','--onnx',type=Path,default=shared.ROOT/'sim2sim/dog27/model/standing_jump_distance_policy.onnx')
    parser.add_argument('--gui-port',type=int,default=8772)
    parser.add_argument('--no-open-browser',action='store_true')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--duration',type=float,default=0.)
    parser.add_argument('--height',type=float,default=.70)
    parser.add_argument('--distance',type=float,default=.15)
    parser.add_argument('--demo',action='store_true')
    args=parser.parse_args()
    limits=JumpSettings()
    if not np.isfinite(args.distance) or not 0<=args.distance<=limits.max_distance:parser.error('--distance must be between 0 and 1.2 m')
    if not np.isfinite(args.height) or not limits.trigger_height<=args.height<=limits.max_height:parser.error('--height must be between .62 and 1 m')
    if not args.policy.expanduser().is_file():
        parser.error(f'RunJump ONNX not found: {args.policy}. Use --policy /path/to/policy.onnx')
    args.policy=args.policy.expanduser()
    out=shared.ROOT/'sim2sim/dog27/generated/runjump';out.mkdir(parents=True,exist_ok=True)
    shared.prepare_robot(out/'robot.xml')
    scene=shared.compose_scene(out/'robot.xml',{'flat':shared.flat_map(out/'flat.xml')},out/'scene.xml',robot_body_name='base_link')
    model=shared.mujoco.MjModel.from_xml_path(str(scene))
    p=RunJumpPlayer(model,args.policy.resolve(),(0.,0.,.5,0.))
    runtime=None
    if not args.headless:
        cfg=shared.make_runtime_config(gui=True,title='Dog27 RunJump · 平地单次跳跃',
            maps={'flat':'平地'},map_spawns={'flat':{'position':[0.,0.,.5],'quaternion':[1.,0.,0.,0.]}},
            kp=80.,kd=2.,torque_limit=60.,initial_position=[0.,0.,.5],command=(.4,.2,.5,.4),
            port=args.gui_port,open_browser=False,render={'width':960,'height':720,'fps':30},
            parameters=[ParameterSpec('jump_height','目标机身高度 (m)',limits.trigger_height,limits.max_height,.01,args.height),
                        ParameterSpec('jump_distance','首次落地目标距离 (m，0=原地跳)',0.,limits.max_distance,.01,args.distance)],
            actions=[ActionSpec('jump_once','单次跳跃 (J)','j')])
        cfg['runtime_parameter_schema']['commands']=cfg['runtime_parameter_schema']['commands'][:3]
        runtime=shared.RuntimeControl(cfg,map_names=['flat'],base_body_name='base_link')
        runtime.panel.html += JUMP_STATUS_UI
        print(f'GUI http://127.0.0.1:{args.gui_port} | J 单次跳跃 | W/S 前后 Q/E 转向',flush=True)
    message='设置高度和距离后按J立定跳远；无移动指令则落地后停车。'
    def publish_status():
        if runtime is None:return
        with runtime.panel.lock:
            runtime.panel.state['runjump_status']=player_status(p,message,args.policy)
    publish_status()
    if runtime is not None and not args.no_open_browser:runtime.panel.open_browser()
    start=tick=time.perf_counter();report=-1;demo_period=-1
    duration=args.duration or (20. if args.headless else 0.)
    try:
        while runtime is None or runtime.is_running():
            elapsed=time.perf_counter()-start
            if duration and elapsed>=duration:break
            with runtime.model_lock if runtime else shared.nullcontext():
                command=np.zeros(3,np.float32);state=None
                if runtime:
                    runtime.update_command();state=runtime.runtime_control(model,p.data)
                    if runtime.consume_reset():
                        p.reset();runtime.reset_simulation_state();message='已重置；高度指令可直接触发跳跃。'
                    c=runtime.config['command'];command[:]=c['linear_x'],c['linear_y'],c['yaw']
                    if 'jump_once' in runtime.consume_actions():
                        accepted=request_distance_jump(p,state['jump_height'],state['jump_distance'],command)
                        message=(f'已接受跳跃；目标高度 {state["jump_height"]:.2f}m、首次落地距离 {state["jump_distance"]:.2f}m。'
                                 if accepted else '未接受：上次跳跃或落地缓冲尚未结束。')
                        print('[jump]',message,flush=True)
                if args.demo and elapsed>1 and int((elapsed-1)//4)!=demo_period:
                    demo_period=int((elapsed-1)//4);request_distance_jump(p,args.height,args.distance,command)
                p.step(command,runtime,state)
                if not p.finite():raise FloatingPointError('Non-finite simulation')
                if p.machine.events['failure'][0]:message='本次跳跃失败或超时。'
                if p.machine.events['landing'][0]:message='首次落地距离已冻结，正在观察落地缓冲。'
                if p.machine.events['complete'][0]:message='跳跃成功：高度、距离和落地稳定性达标。' if p.machine.events['success'][0] else '恢复完成，但跳跃高度、距离或落地稳定性未达标。'
                publish_status()
            if int(elapsed)!=report:
                report=int(elapsed);s=p.machine
                print(f'{elapsed:.1f}s phase={s.stage[0]} h={s.command[0,3]:.3f} d={s.command[0,4]:.3f} apex={s.apex[0]:.3f} landing_distance={s.distance[0]:.3f}',flush=True)
            tick+=shared.POLICY_DT;delay=tick-time.perf_counter()
            if delay>0:time.sleep(delay)
            elif delay < -shared.POLICY_DT:tick=time.perf_counter()
    except KeyboardInterrupt:pass
    finally:
        if runtime:runtime.close()

if __name__=='__main__':main()
