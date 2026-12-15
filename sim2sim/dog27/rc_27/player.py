"""27RC obstacle-course GUI with validated ONNX policy switching."""
from __future__ import annotations

import argparse
from base64 import b64encode
from dataclasses import dataclass
import errno
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import yaml
from runtime_control import ActionSpec, ParameterSpec
from sim2sim.dog27.common import player as shared
from sim2sim.dog27.posture.posture_sim2sim import PosturePlayer
from sim2sim.dog27.jump.jump_player import RunJumpPlayer, validate_metadata
from sim2sim.dog27.common.vision import VisionPlayer, add_depth_camera
from src.assets.robots.dog27.stones_vision import CAMERA_HEIGHT, CAMERA_WIDTH, DEPTH_HISTORY_LAGS, VISION_CONTRACT
from src.assets.robots.dog27.jump import CONTRACT, JumpSettings
from src.assets.robots.dog27 import gap_platform_vision

HERE = Path(__file__).resolve().parent
MAP = 'rc27_obstacle'
VISUAL_MAP = 'visual_course'
GAP_PLATFORM_CAMERA = 'gap_platform_depth'
# start_2: 0.36 m ramp-top platform, facing the stairs along world +X.
# Keep 0.50 m robot spawn clearance above the platform, as on flat ground.
DEFAULT_SPAWN = (-5.95, -1.90, .86, 0.)
OBS = 'base_ang_vel,projected_gravity,command,phase,joint_pos,joint_vel,wheel_joint_vel,actions'


@dataclass(frozen=True)
class Policy:
    path: Path
    inputs: int
    contract: str = ""

    @property
    def key(self):
        return 'rc27_model_' + hashlib.sha256(str(self.path).encode()).hexdigest()[:16]

    @property
    def label(self):
        try:
            name = str(self.path.relative_to(shared.ROOT))
        except ValueError:
            name = str(self.path)
        if self.contract == VISION_CONTRACT:
            return f"{name} [梅花桩视觉]"
        if self.contract == gap_platform_vision.VISION_CONTRACT:
            return f"{name} [高台／沟壑视觉]"
        kind = "跑跳" if self.contract == CONTRACT else (
            "无相位移动" if self.inputs == 265 else ("站立/低趴" if self.inputs == 285 else "普通移动"))
        return f'{name} [{kind}]'


def inspect_policy(path):
    """Reject unrelated robot policies before exposing them in the selector."""
    path = path.expanduser().resolve()
    options = shared.ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = shared.ort.InferenceSession(str(path), sess_options=options,
                                         providers=['CPUExecutionProvider'])
    meta = session.get_modelmeta().custom_metadata_map
    contract = meta.get('policy_contract')
    if contract in (VISION_CONTRACT, gap_platform_vision.VISION_CONTRACT):
        inputs = {i.name: i.shape for i in session.get_inputs()}
        if (inputs != {'obs': [1, 265],
                       'depth': [1, len(DEPTH_HISTORY_LAGS), CAMERA_HEIGHT, CAMERA_WIDTH]}
                or session.get_outputs()[0].shape != [1, 16]):
            raise ValueError('视觉模型需要 265 维本体观测和 4 帧深度图')
        return Policy(path, 265, contract)
    if len(session.get_inputs()) != 1:
        raise ValueError('不支持的 ONNX 输入协议')
    inp, out = session.get_inputs()[0], session.get_outputs()[0]
    if inp.shape not in ([1, 265], [1, 275], [1, 285]) or out.shape != [1, 16]:
        raise ValueError(f'需要 [1,265/275/285] -> [1,16]，实际 {inp.shape} -> {out.shape}')
    size = inp.shape[-1]
    if meta.get('policy_contract') == CONTRACT:
        validate_metadata(meta)
        if size != 275: raise ValueError('RunJump requires 275 inputs')
        return Policy(path,size,CONTRACT)
    expected_obs = OBS.replace(',phase','') if size == 265 else OBS + (',posture' if size == 285 else '')
    if meta.get('observation_names') != expected_obs:
        raise ValueError('观测项顺序不匹配')
    history = np.fromstring(meta.get('observation_terms_history_length', ''), sep=',')
    if len(history) != len(expected_obs.split(',')) or not np.all(history == shared.HISTORY):
        raise ValueError('观测历史长度不匹配')
    p = shared.no_phase_robot_profile(meta) if size == 265 else shared.robot_profile()
    names = meta.get('joint_names', '').split(',')
    if set(names) != set(p.leg_joints + p.wheel_joints):
        raise ValueError('关节名称不匹配')
    defaults = dict(zip(names, np.fromstring(meta.get('default_joint_pos', ''), sep=',')))
    if not np.allclose([defaults.get(n, np.nan) for n in p.leg_joints], p.default_q, atol=.00051):
        raise ValueError('默认站姿不匹配')
    scale = np.fromstring(meta.get('action_scale', ''),sep=',')
    if scale.size not in (1,12) or not np.allclose(scale,p.leg_scale):
        raise ValueError('动作缩放不匹配')
    return Policy(path, size)


@dataclass(frozen=True)
class KeyMapping:
    default: str
    toggle: str
    slots: dict
    jump: str = "j"

    @property
    def paths(self):
        return [entry[1] for entry in self.slots.values() if entry is not None]

    def actions(self):
        actions = {'rc27_toggle_posture': self.toggle, 'rc27_jump': self.jump}
        actions.update({'rc27_slot_' + key: key for key in self.slots})
        return actions

    def label(self, policy):
        names = [f'[{key}] {entry[0]}' for key,entry in self.slots.items()
                 if entry is not None and entry[1] == policy.path]
        return (' / '.join(names) + ' · ' if names else '') + policy.label


def load_key_mapping(path):
    path = path.expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict) or not isinstance(raw.get('models'), dict):
        raise ValueError('YAML 必须包含 models 映射')
    toggle = str(raw.get('posture_toggle_key', 'p')).lower()
    if len(toggle) != 1 or not toggle.isascii() or not toggle.isalpha() or toggle in 'wsadqe':
        raise ValueError('姿态切换键必须是单个英文字母，且不能与移动按键冲突')
    slots = {}
    for key,entry in raw['models'].items():
        key = str(key)
        if len(key) != 1 or key not in '123456789':
            raise ValueError('模型快捷键必须为 1～9')
        if entry is None:
            slots[key] = None
        else:
            if not isinstance(entry, dict) or not isinstance(entry.get('policy'), str):
                raise ValueError(f'模型 {key} 需要 policy 路径，或设置为 null')
            policy = Path(entry['policy']).expanduser()
            if not policy.is_absolute():
                policy = path.parent / policy
            slots[key] = (str(entry.get('name', '模型 ' + key)), policy.resolve())
    default = str(raw.get('default_model', '1'))
    if default not in slots or slots[default] is None:
        raise ValueError('default_model 必须指向已配置的模型槽位')
    jump = str(raw.get('jump_key','j')).lower()
    if len(jump)!=1 or not jump.isascii() or not jump.isalpha() or jump in 'wsadqe' or jump==toggle:
        raise ValueError('跳跃键必须为独立的单个英文字母')
    return KeyMapping(default, toggle, slots, jump)


def apply_slider_settings(config, path):
    """Apply YAML initial values and bounds to the actual runtime UI/state."""
    raw = yaml.safe_load(path.expanduser().read_text(encoding='utf-8'))
    groups = raw.get('sliders', {})
    if not isinstance(groups, dict):
        raise ValueError('sliders 必须按 commands/control/model 分组')
    limits = JumpSettings()
    for group, entries in groups.items():
        if group not in config['runtime_parameter_schema'] or not isinstance(entries, dict):
            raise ValueError(f'无效滑条分组：{group}')
        schema = config['runtime_parameter_schema'][group]
        indices = {row[0]: i for i, row in enumerate(schema)}
        for key, values in entries.items():
            if key not in indices or not isinstance(values, dict):
                raise ValueError(f'无效滑条：{group}.{key}')
            if set(values) != {'initial', 'min', 'max', 'step'}:
                raise ValueError(f'{key} 需要 initial/min/max/step 四项')
            row = schema[indices[key]]
            spec = ParameterSpec(key, row[1], float(values['min']), float(values['max']),
                                 float(values['step']), float(values['initial']), group=group)
            if key == 'jump_height' and not limits.trigger_height <= spec.minimum < spec.maximum <= limits.max_height:
                raise ValueError('跳跃高度滑条范围必须在0.62～1m内')
            if key == 'jump_distance' and not 0 <= spec.minimum < spec.maximum <= limits.max_distance:
                raise ValueError('跳跃距离滑条范围必须在0～1.2m内')
            schema[indices[key]] = spec.schema_row()
            config['runtime_parameters'][key] = spec.default
            if key in config['command']:
                config['command'][key] = spec.default
            if key in config['control']:
                config['control'][key] = spec.default
            if key == 'gravity_z':
                config['simulation']['gravity_z'] = spec.default
    return config


class Catalog:
    def __init__(self, roots, explicit=()):
        self.roots = roots
        self.explicit = set(explicit)
        self.policies = {}
        self.cache = {}
        self.rejected = {}

    def refresh(self):
        paths = {p.expanduser().resolve() for p in self.explicit}
        for root in self.roots:
            root = root.expanduser().resolve()
            if root.is_dir():
                paths.update(p.resolve() for p in root.rglob('*.onnx'))
        policies, rejected = {}, {}
        for path in sorted(paths):
            try:
                stat = path.stat()
                stamp = (stat.st_mtime_ns, stat.st_size)
                cached = self.cache.get(path)
                if cached is None or cached[0] != stamp:
                    try:
                        result = inspect_policy(path)
                    except Exception as exc:
                        result = str(exc)
                    self.cache[path] = (stamp, result)
                result = self.cache[path][1]
                if isinstance(result, Policy):
                    policies[result.key] = result
                else:
                    rejected[str(path)] = result
            except OSError as exc:
                rejected[str(path)] = str(exc)
        self.policies, self.rejected = policies, rejected


# Extend this entry point's panel only; the shared runtime package stays intact.
MODEL_UI = r'''
<section style="margin:12px 0"><h2>模型测试</h2>
<label><span>ONNX 模型</span><select id="rc27-select" style="grid-column:1/-1"></select></label>
<button id="rc27-refresh" class="secondary">刷新模型列表</button>
<div id="rc27-depth-panel" hidden>
<p>策略深度图 · 最新帧（近亮远暗）</p>
<canvas id="rc27-depth" width="64" height="48" style="width:100%;max-width:320px;height:auto;image-rendering:pixelated"></canvas>
</div>
<p id="rc27-status"></p><p id="rc27-error" style="color:#ffae9b"></p>
<p class="keys">原地切换模型，保留物理状态并清空策略历史。数字键切换模型，P 切换站立/低趴，J 单次跳跃（跑跳模型）；映射来自 config/dog27.yaml。</p></section>
<script>
const rcSelect=document.getElementById('rc27-select');
let rcSignature='',rcPending=false;
rcSelect.onchange=async()=>{
  rcPending=true;rcSelect.disabled=true;releaseMotionKeys();
  try{await fetch('/api/action',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:rcSelect.value})})}
  finally{setTimeout(()=>{rcPending=false;rcSelect.disabled=false},300)}
};
document.getElementById('rc27-refresh').onclick=()=>action('rc27_refresh');
async function rcRefresh(){
  try{
    const s=await fetch('/api/state').then(r=>r.json()),v=s.rc27_info;if(!v)return;
    actionKeys.clear();for(const [name,key] of Object.entries(v.shortcuts))actionKeys.set(key,name);
    const signature=JSON.stringify(v.models);
    if(signature!==rcSignature){rcSignature=signature;rcSelect.replaceChildren();for(const m of v.models){let o=document.createElement('option');o.value=m.key;o.textContent=m.label;rcSelect.append(o)}}
    if(!rcPending)rcSelect.value=v.active;
    document.getElementById('rc27-status').textContent='当前：'+v.label+' | '+v.mode+' | 机身高度 '+v.height_mm+' mm | 实际指令 '+v.command.join(', ');
    document.getElementById('rc27-error').textContent=v.error;
    document.getElementById('rc27-depth-panel').hidden=!v.depth;
    if(v.depth){
      const canvas=document.getElementById('rc27-depth'),ctx=canvas.getContext('2d');
      const image=ctx.createImageData(canvas.width,canvas.height),gray=atob(v.depth);
      for(let i=0;i<gray.length;i++){
        const value=gray.charCodeAt(i),j=i*4;
        image.data[j]=image.data[j+1]=image.data[j+2]=value;image.data[j+3]=255;
      }
      ctx.putImageData(image,0,0);
    }
  }catch(e){}
}
rcRefresh();setInterval(rcRefresh,300);
</script>
'''


def extend_panel(runtime):
    panel = runtime.panel
    panel.allowed_actions.add('rc27_refresh')
    panel.html += MODEL_UI


def load_player(model, policy, spawn):
    if policy.contract == VISION_CONTRACT:
        return VisionPlayer(model, policy.path, spawn)
    if policy.contract == gap_platform_vision.VISION_CONTRACT:
        return VisionPlayer(
            model, policy.path, spawn, contract=policy.contract,
            camera_pos=gap_platform_vision.CAMERA_POS,
            camera_quat_wxyz=gap_platform_vision.CAMERA_QUAT,
            camera_fovy=gap_platform_vision.CAMERA_FOVY, camera_name=GAP_PLATFORM_CAMERA,
        )
    if policy.contract == CONTRACT:
        return RunJumpPlayer(model, policy.path, spawn)
    if policy.inputs == 285:
        return PosturePlayer(model, policy.path, spawn)
    return shared.Player(model, policy.path, spawn)


def switch_player(model, policy, spawn, previous):
    """Load first, then hand over the live MuJoCo state without resetting it."""
    candidate = load_player(model, policy, spawn)
    # Reuse the complete MjData, including free-base pose, all joint positions,
    # velocities, simulation time and solver warm-start state.
    candidate.data = previous.data
    candidate.steps = previous.steps
    if isinstance(candidate,RunJumpPlayer) and isinstance(previous,RunJumpPlayer):
        if candidate.machine.settings == previous.machine.settings:
            candidate.machine = previous.machine
        elif previous.machine.busy[0]:
            raise ValueError("Active jump protocol settings differ; switch after recovery")
    if isinstance(candidate, PosturePlayer) and isinstance(previous, PosturePlayer):
        candidate.mode, candidate.blend = previous.mode, previous.blend
    return candidate


def effective_command(player, command):
    if isinstance(player, VisionPlayer) and player.camera_name != GAP_PLATFORM_CAMERA:
        return np.array([.25, 0., 0.], dtype=np.float32)
    command = np.asarray(command, dtype=np.float32).copy()
    if isinstance(player, PosturePlayer) and (player.mode or player.blend > .01):
        command[0] = np.clip(command[0], -.4, .4)
        command[1] = 0.
        command[2] = np.clip(command[2], -.6, .6)
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'config/dog27.yaml', help='Model/key YAML mapping')
    parser.add_argument('--policy', '--onnx', type=Path, help='Initial ONNX (also added to the selector)')
    parser.add_argument('--model-dir', type=Path, action='append', default=[], help='Additional ONNX directory; repeatable')
    parser.add_argument('--gui-port', type=int, default=8770, help='首选端口，占用时自动换端口；0 由系统分配')
    parser.add_argument('--no-open-browser', action='store_true')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--duration', type=float, default=0.)
    parser.add_argument('--spawn', type=float, nargs=4, default=DEFAULT_SPAWN,
                        metavar=('X','Y','Z','YAW'), help='默认坡顶第二起点，朝向楼梯；启动和重置共用此位置')
    args = parser.parse_args()
    if not 0 <= args.gui_port <= 65535:
        parser.error('--gui-port 必须在 0 到 65535 之间')
    mapping = load_key_mapping(args.config)
    roots = [HERE/'model', *args.model_dir]
    explicit = [*mapping.paths, *([args.policy] if args.policy else [])]
    catalog = Catalog(roots, explicit)
    catalog.refresh()
    if args.policy:
        initial = inspect_policy(args.policy)
    elif mapping.slots[mapping.default][1].exists():
        initial = inspect_policy(mapping.slots[mapping.default][1])
    elif catalog.policies:
        initial = next(iter(catalog.policies.values()))
    else:
        parser.error(f'没有兼容的 Dog27 ONNX。请将模型放入 {HERE / "model"}，或使用 --policy /path/to/policy.onnx')
    catalog.policies[initial.key] = initial
    output = HERE/'generated'
    output.mkdir(parents=True, exist_ok=True)
    shared.prepare_robot(output/'dog27.xml')
    add_depth_camera(output/'dog27.xml')
    add_depth_camera(
        output/'dog27.xml', name=GAP_PLATFORM_CAMERA, pos=gap_platform_vision.CAMERA_POS,
        quat=gap_platform_vision.CAMERA_QUAT, fovy=gap_platform_vision.CAMERA_FOVY,
    )
    course = shared.rc27_obstacle_map(output/'rc27_obstacle.xml')
    map_specs = {MAP: course}
    map_labels = {MAP: '27RC 障碍赛'}
    spawns = {MAP: tuple(args.spawn)}
    if not args.headless:
        visual = HERE.parent/'maps'/VISUAL_MAP
        metadata = json.loads((visual/'scene.json').read_text(encoding='utf-8'))
        qw, qx, qy, qz = metadata['spawn_quaternion']
        yaw = np.arctan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))
        spawns[VISUAL_MAP] = (*metadata['spawn_position'], yaw)
        map_specs[VISUAL_MAP] = shared.MapSpec(visual/'terrain.xml', minimum_box_half_thickness=0.)
        map_labels[VISUAL_MAP] = '视觉障碍场（Visual Course）'
    scene = shared.compose_scene(output/'dog27.xml', map_specs, output/'scene.xml',
                                 robot_body_name='base_link', minimum_box_half_thickness=0.)
    model = shared.mujoco.MjModel.from_xml_path(str(scene))
    spawn = spawns[MAP]
    player = load_player(model, initial, spawn)
    active, error, runtime = initial, '', None
    print(f'[map] 27RC 障碍赛\n[policy] {active.path} ({active.inputs} inputs)', flush=True)
    if not args.headless:
        x,y,z,yaw = spawn
        q = [np.cos(yaw/2),0.,0.,np.sin(yaw/2)]
        config = shared.make_runtime_config(
            gui=True, title='Dog27 · 27RC 障碍赛模型测试', maps=map_labels,
            map_spawns={
                name: {'position': pose[:3], 'quaternion': [np.cos(pose[3]/2), 0., 0., np.sin(pose[3]/2)]}
                for name, pose in spawns.items()
            },
            kp=80., kd=2., torque_limit=60., initial_position=[x,y,z], initial_quaternion=q,
            command=(.4,.2,.5,.4), port=args.gui_port, open_browser=False,
            render={'width':960,'height':720,'fps':30},
            parameters=[ParameterSpec('jump_height','跳跃目标高度 (m)',JumpSettings().trigger_height,JumpSettings().max_height,.01,.70),ParameterSpec('jump_distance','首次落地目标距离 (m)',0.,JumpSettings().max_distance,.01,.15)],
            actions=[ActionSpec('rc27_toggle_posture', '站立 / 低趴', mapping.toggle),ActionSpec('rc27_jump','单次跳跃',mapping.jump)])
        config['runtime_parameter_schema']['commands'] = config['runtime_parameter_schema']['commands'][:3]
        apply_slider_settings(config, args.config)
        try:
            runtime = shared.RuntimeControl(config, map_names=list(map_specs), base_body_name='base_link')
        except OSError as exc:
            if getattr(exc.__cause__ or exc, 'errno', None) != errno.EADDRINUSE:
                raise
            print(f'[GUI] 端口 {args.gui_port} 已占用，改由系统分配空闲端口', flush=True)
            config['runtime_ui']['port'] = 0
            runtime = shared.RuntimeControl(config, map_names=list(map_specs), base_body_name='base_link')
        active_map = None
        original_geom_groups = model.geom_group.copy()
        extend_panel(runtime)
        print(f'[GUI] {runtime.panel.url} | W/S 前后 A/D 横移 Q/E 转向 | 下拉框切换模型', flush=True)
        if not args.no_open_browser:
            # Open only after installing the model selector and state.
            runtime.panel.open_browser()
    def publish(command):
        if runtime is None:
            return
        info = {
            'models':[{'key':p.key,'label':mapping.label(p)} for p in catalog.policies.values()],
            'shortcuts':mapping.actions(),
            'active':active.key,'label':mapping.label(active),
            'mode':(f'跑跳阶段 {player.machine.stage[0]} / 高度 {player.machine.command[0,3]:.2f} / 距离 {player.machine.command[0,4]:.2f}' if isinstance(player,RunJumpPlayer) else ('低趴' if player.mode else '站立')+f' / 过渡 {player.blend:.0%}' if isinstance(player,PosturePlayer) else '普通移动模型'),
            'height_mm':round(float(player.data.qpos[2])*1000),
            'command':[round(float(v),2) for v in command],'error':error,
        }
        if isinstance(player, VisionPlayer):
            info['mode'] = ('高台／沟壑视觉 · 键盘控制' if player.camera_name == GAP_PLATFORM_CAMERA
                            else '梅花桩自动通行')
            gray = np.uint8(255 * np.clip((.65 - player.frame[0, 0]) / .55, 0., 1.))
            info['depth'] = b64encode(gray.tobytes()).decode('ascii')
        with runtime.panel.lock:
            runtime.panel.allowed_actions.update(catalog.policies)
            runtime.panel.allowed_actions.update(mapping.actions())
            runtime.panel.state['rc27_info'] = info
    publish(np.zeros(3))
    duration = args.duration or (20. if args.headless else 0.)
    start = tick = time.perf_counter()
    reported = -1
    try:
        while runtime is None or runtime.is_running():
            elapsed = time.perf_counter()-start
            if duration and elapsed >= duration:
                break
            with runtime.model_lock if runtime else shared.nullcontext():
                command, state = np.zeros(3,np.float32), None
                if runtime:
                    runtime.update_command()
                    state = runtime.runtime_control(model,player.data)
                    if runtime.maps.active_map != active_map:
                        active_map = runtime.maps.active_map
                        spawn = spawns[active_map]
                        player.spawn = spawn
                        for name, group in runtime.maps.groups.items():
                            ids = group['ids']
                            model.geom_group[ids] = original_geom_groups[ids] if name == active_map else 5
                        print(f'[spawn] {active_map} {spawn}', flush=True)
                    actions = runtime.consume_actions()
                    if runtime.consume_reset():
                        player.reset()
                        runtime.reset_simulation_state()
                    if 'rc27_refresh' in actions:
                        try:
                            updated = load_key_mapping(args.config)
                            mapping = updated
                            catalog.explicit = set([*mapping.paths, *([args.policy] if args.policy else [])])
                            catalog.refresh()
                        except Exception as exc:
                            error = f'刷新配置失败，保留当前映射：{exc}'
                            actions.discard('rc27_refresh')
                        catalog.policies.setdefault(active.key,active)
                        if 'rc27_refresh' in actions:
                            error = f'已发现 {len(catalog.policies)} 个兼容模型，跳过 {len(catalog.rejected)} 个不兼容/损坏文件。'
                    requests = sorted(k for k in actions if k.startswith('rc27_model_'))
                    for slot in sorted(mapping.slots):
                        if 'rc27_slot_' + slot not in actions:
                            continue
                        entry = mapping.slots[slot]
                        if entry is None:
                            error = f'按键 {slot} 尚未配置模型，请编辑 {args.config} 后刷新。'
                        else:
                            try:
                                chosen = inspect_policy(entry[1])
                                catalog.policies[chosen.key] = chosen
                                requests = [chosen.key]
                            except Exception as exc:
                                error = f'按键 {slot} 加载失败，保留当前模型：{exc}'
                    if requests:
                        try:
                            chosen = catalog.policies[requests[-1]]
                            # Revalidate replacements at the same path. Keep old
                            # player/data alive if validation/loading fails.
                            chosen = inspect_policy(chosen.path)
                            candidate = switch_player(model,chosen,spawn,player)
                            previous = player
                            player,active,error = candidate,chosen,''
                            if isinstance(previous, VisionPlayer):
                                previous.close()
                            catalog.policies[chosen.key] = chosen
                            with runtime.panel.lock:
                                runtime.panel.pressed_keys.clear()
                            for key in ['linear_x','linear_y','yaw']:
                                runtime.config['command'][key] = 0.
                            runtime.reset_simulation_state()
                            print(f'[switch] {active.path} ({active.inputs} inputs); preserving live position/state',flush=True)
                        except Exception as exc:
                            error = f'切换失败，保留当前模型：{exc}'
                            print(error,flush=True)
                    if isinstance(player,PosturePlayer):
                        if 'rc27_toggle_posture' in actions:
                            player.mode = 1 - player.mode
                    elif 'rc27_toggle_posture' in actions:
                        error = '当前普通移动模型不支持站立/低趴切换，请选择姿态模型。'
                    if 'rc27_jump' in actions:
                        if not isinstance(player,RunJumpPlayer):
                            error='当前模型不支持跑跳，请选择 Dog27-RunJump 模型。'
                        elif player.request_jump(state['jump_height'],state['jump_distance']):
                            error=''
                        else:
                            error='跳跃未接受：高度脉冲或首次腾空尚未结束。'
                    c = runtime.config['command']
                    command[:] = c['linear_x'],c['linear_y'],c['yaw']
                applied = effective_command(player,command)
                if isinstance(player,RunJumpPlayer):
                    player.step(command,runtime,state)
                    applied=player.machine.command[0,:3]
                else:
                    player.step(applied,runtime,state)
                if not player.finite():
                    player.reset()
                    error='仿真出现非有限状态，已重置机器人。'
                publish(applied)
            if int(elapsed)!=reported:
                reported=int(elapsed)
                print(f'[state {elapsed:.1f}s] model={active.path.name} cmd={applied.round(2)} xy={player.data.qpos[:2].round(3)}',flush=True)
            tick += shared.POLICY_DT
            delay=tick-time.perf_counter()
            if delay>0: time.sleep(delay)
            elif delay < -shared.POLICY_DT: tick=time.perf_counter()
    except KeyboardInterrupt:
        pass
    finally:
        if runtime: runtime.close()
        if isinstance(player, VisionPlayer):
            player.close()


if __name__ == '__main__':
    main()
