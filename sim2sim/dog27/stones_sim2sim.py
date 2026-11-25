"""Native MuJoCo GUI for Dog27 stepping-stone vision ONNX (proprio + depth)."""
from pathlib import Path
import argparse,json,os,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
if '--headless' in sys.argv:os.environ.setdefault('MUJOCO_GL','egl')
import numpy as np
import mujoco
import onnxruntime as ort
from sim2sim.dog27 import player as shared
from src.assets.robots.dog27.stones_vision import (
    VISION_CONTRACT,CAMERA_NAME,CAMERA_POS,CAMERA_WIDTH,CAMERA_HEIGHT,CAMERA_FOVY,
    DEPTH_NEAR,DEPTH_FAR,DEPTH_HISTORY_LAGS,camera_quat,stone_layout)


def add_depth_camera(robot, *, pos=CAMERA_POS, quat=None, fovy=CAMERA_FOVY, name=CAMERA_NAME):
    import xml.etree.ElementTree as ET
    tree=ET.parse(robot);body=tree.getroot().find(".//body[@name='base_link']")
    ET.SubElement(body,'camera',name=name,pos=' '.join(map(str,pos)),
                  quat=' '.join(map(str,camera_quat() if quat is None else quat)),fovy=str(fovy))
    tree.write(robot,encoding='utf-8',xml_declaration=True)

def build_scene(output,difficulty=1.):
    output.mkdir(parents=True,exist_ok=True)
    robot=output/'robot.xml';shared.prepare_robot(robot)
    add_depth_camera(robot)
    # Keep CPU deployment independent of Torch/mjlab.
    import xml.etree.ElementTree as E
    root=E.Element('mujoco',model='stepping_stones');world=E.SubElement(root,'worldbody')
    def box(name,pos,size,color):E.SubElement(world,'geom',name=name,type='box',pos=' '.join(map(str,pos)),size=' '.join(map(str,size)),rgba=color,condim='3',friction='1 .005 .0001')
    centres,size,height=stone_layout(difficulty)
    box('floor',[4,4,-.05],[4,4,.05],'.22 .22 .22 1')
    box('entry',[1.4,4,height/2],[.4,.4,height/2],'.35 .62 .2 1')
    box('exit',[4.1,4,height/2],[.4,.4,height/2],'.35 .62 .2 1')
    for i,(x,y) in enumerate(centres):box(f'stone_{i}',[1+x,4+y,height/2],[size/2,size/2,height/2],'.35 .62 .2 1')
    terrain=output/'stones.xml';E.ElementTree(root).write(terrain,encoding='utf-8',xml_declaration=True)
    scene=shared.compose_scene(robot,{'stones':shared.MapSpec(terrain,minimum_box_half_thickness=0.)},output/'scene.xml',robot_body_name='base_link')
    return scene,(1.4,4.,height+.5,0.)


class VisionPlayer(shared.Player):
    def __init__(self, model, policy, spawn, *, contract=VISION_CONTRACT,
                 camera_pos=CAMERA_POS, camera_quat_wxyz=None, camera_fovy=CAMERA_FOVY, camera_name=CAMERA_NAME):
        super().__init__(model,None,spawn)
        options=ort.SessionOptions();options.intra_op_num_threads=options.inter_op_num_threads=1
        session=ort.InferenceSession(str(policy),sess_options=options,providers=['CPUExecutionProvider'])
        meta=session.get_modelmeta().custom_metadata_map
        if meta.get('policy_contract')!=contract:raise ValueError(f'需要视觉模型协议 {contract}')
        self.depth_lags=tuple(json.loads(meta.get('depth_history_lags','[0]')))
        if self.depth_lags not in ((0,),DEPTH_HISTORY_LAGS):
            raise ValueError('不支持的深度历史间隔')
        if {i.name:i.shape for i in session.get_inputs()}!={'obs':[1,265],'depth':[1,len(self.depth_lags),CAMERA_HEIGHT,CAMERA_WIDTH]}:
            raise ValueError('视觉模型输入与深度历史配置不符')
        if session.get_outputs()[0].shape!=[1,16]:raise ValueError('模型动作维度必须为16')
        expected='base_ang_vel,projected_gravity,command,joint_pos,joint_vel,wheel_joint_vel,actions'
        if meta.get('observation_names')!=expected:raise ValueError('观测顺序不匹配')
        if not np.allclose(json.loads(meta['camera_pos']),camera_pos) or not np.allclose(json.loads(meta['camera_quat']),camera_quat() if camera_quat_wxyz is None else camera_quat_wxyz):raise ValueError('相机安装参数不匹配')
        if float(meta['camera_fovy'])!=camera_fovy or float(meta['depth_far'])!=DEPTH_FAR or float(meta['depth_near'])!=DEPTH_NEAR:raise ValueError('相机内参或深度处理不匹配')
        names=meta['joint_names'].split(',');defaults=dict(zip(names,np.fromstring(meta['default_joint_pos'],sep=',')))
        if not np.allclose([defaults[n] for n in self.profile.leg_joints],self.profile.default_q,atol=.00051):raise ValueError('参考角不匹配')
        if not np.allclose(np.fromstring(meta['action_scale'],sep=','),self.profile.leg_scale):raise ValueError('动作尺度不匹配')
        if not np.array_equal(np.fromstring(meta['observation_terms_history_length'],sep=','),np.full(7,5)):raise ValueError('历史帧不匹配')
        # MuJoCo stores znear as a fraction of scene extent. Keep a 2 cm
        # physical near plane so the front hips remain visible as in training.
        model.vis.map.znear=.02/model.stat.extent
        self.renderer=mujoco.Renderer(model,height=CAMERA_HEIGHT,width=CAMERA_WIDTH)
        self.renderer.enable_depth_rendering();self.option=mujoco.MjvOption()
        self.option.geomgroup[:]=0;self.option.geomgroup[[0,2,3]]=1
        self.obs=shared.ActorObservation(self.profile,include_phase=False)
        self.input_name='obs';self.output_name=session.get_outputs()[0].name
        self.frame=np.ones((1,len(self.depth_lags),CAMERA_HEIGHT,CAMERA_WIDTH),np.float32)
        self.depth_history=[]
        self.camera_name=camera_name
        owner=self
        class DepthSession:
            def run(self,outputs,inputs):return session.run(outputs,{**inputs,'depth':owner.frame})
        self.session=DepthSession()

    def reset(self):
        super().reset()
        self.depth_history=[]

    def step(self,command,runtime=None,state=None):
        self.renderer.update_scene(self.data,camera=self.camera_name,scene_option=self.option)
        depth=self.renderer.render()
        depth=np.where(np.isfinite(depth)&(depth>0),depth,DEPTH_FAR)
        image=(np.clip(depth,DEPTH_NEAR,DEPTH_FAR)/DEPTH_FAR).astype(np.float32)
        self.depth_history.insert(0,image)
        del self.depth_history[self.depth_lags[-1]+1:]
        self.frame=np.stack([self.depth_history[min(lag,len(self.depth_history)-1)]
                             for lag in self.depth_lags])[None]
        super().step(command,runtime,state)

    def close(self):self.renderer.close()


def main(*, default_onnx=None, rc_student=False):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx',type=Path,default=default_onnx,required=default_onnx is None)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--duration',type=float,default=0.)
    parser.add_argument('--vx',type=float,default=.25 if rc_student else 0.)
    if rc_student:
        parser.set_defaults(difficulty=1.)
    else:
        parser.add_argument('--difficulty',type=float,default=1.)
    args=parser.parse_args()
    if not 0<=args.difficulty<=1:parser.error('--difficulty 必须在0～1之间')
    if not args.onnx.is_file():parser.error(f'找不到 ONNX 模型: {args.onnx}')
    scene_name='rc27_stones_student' if rc_student else 'stones_vision'
    scene,spawn=build_scene(Path(__file__).parent/'generated'/scene_name,args.difficulty)
    model=mujoco.MjModel.from_xml_path(str(scene));player=VisionPlayer(model,args.onnx,spawn)
    class RcStudentCommands(shared.Commands):
        def on_key(self,code):
            # The Student has only been trained on forward obstacle traversal.
            if code not in (ord('W'),ord('S'),ord('X'),ord('R'),ord(' ')):return
            if code in (ord('W'),ord('S')):
                self.value[0]=np.clip(self.value[0]+(.05 if code==ord('W') else -.05),0.,.35)
                print(f'[command] vx={self.value[0]:.2f} m/s')
                return
            super().on_key(code)
    if rc_student and not 0.<=args.vx<=.35:parser.error('--vx 必须在 0～0.35 m/s 之间')
    commands=(RcStudentCommands if rc_student else shared.Commands)(np.array([args.vx,0,0],np.float32));viewer=None
    if not args.headless:
        from mujoco import viewer as mj_viewer
        viewer=mj_viewer.launch_passive(model,player.data,key_callback=commands.on_key)
        viewer.cam.type=mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid=player.base_id;viewer.cam.distance=2.8;viewer.cam.elevation=-35
        viewer.cam.azimuth=105
    duration=args.duration or (10. if args.headless else 0.)
    print(f'[policy] {args.onnx} | 深度历史 {player.depth_lags}',flush=True)
    if rc_student:
        print('RC27 Student | W/S 调前进速度 X 清零指令 空格暂停 R 重置；左下角为最新深度帧',flush=True)
    else:
        print('视觉梅花桩 | W/S 前后 A/D 侧移 Q/E 转向 X 清零指令 R 重置；左下角为最新深度帧',flush=True)
    start=time.perf_counter();tick=0
    try:
        while viewer is None or viewer.is_running():
            elapsed=time.perf_counter()-start
            if duration and elapsed>=duration:break
            if commands.reset:player.reset();commands.reset=False
            if not commands.paused:player.step(commands.value)
            if not player.finite():raise FloatingPointError('仿真状态非有限')
            if viewer:
                gray=np.uint8(255*np.clip((.65-player.frame[0,0])/.55,0.,1.))
                pixels=np.repeat(np.repeat(gray,4,axis=0),4,axis=1)
                pixels=np.repeat(pixels[...,None],3,axis=2)
                viewer.set_images((mujoco.MjrRect(0,0,pixels.shape[1],pixels.shape[0]),pixels));viewer.sync()
            if tick%50==0:print(f't={tick*.02:.1f}s pos={player.data.qpos[:3].round(3)} cmd={commands.value}',flush=True)
            tick+=1;delay=start+tick*.02-time.perf_counter()
            if delay>0:time.sleep(delay)
    except KeyboardInterrupt:pass
    finally:
        if viewer:viewer.close()
        player.close()


if __name__=='__main__':main()
