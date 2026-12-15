"""Run the joint obstacle Student in standalone MuJoCo + ONNX Runtime."""
import argparse
from base64 import b64encode
from copy import deepcopy
from pathlib import Path
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MUJOCO_GL', 'egl')

import mujoco
import numpy as np
from runtime_control.runtime import DEFAULT_SCHEMA

from sim2sim.dog27.common import player as shared
from sim2sim.dog27.common.depth_panel import LEFT_DEPTH_HTML
from sim2sim.dog27.common.vision import add_depth_camera, VisionPlayer
from src.assets.robots.dog27.gap_platform_vision import (
    CAMERA_FOVY, CAMERA_POS, CAMERA_QUAT, VISION_CONTRACT,
)
from src.assets.robots.dog27.stones_vision import DEPTH_HISTORY_LAGS

DEFAULT_ONNX = ROOT / 'logs/dog_27/gap_platform/model_1900.onnx'
EDGE = 4.
MIN_SIZE_CM = 10
SIZE_STEP_CM = 5
MAX_SIZE_CM = {'gap': 80, 'platform': 100}
SIZE_KEYS = {'gap': 'gap_width_cm', 'platform': 'platform_height_cm'}


def build_map(directory, name, size):
    terrain = name.split('_', 1)[0]
    root = ET.Element('mujoco')
    world = ET.SubElement(root, 'worldbody')

    def slab(name, left, right, bottom, top):
        ET.SubElement(world, 'geom', name=name, type='box',
                      pos=f'{(left+right)/2} 4 {(bottom+top)/2}',
                      size=f'{(right-left)/2} 4 {(top-bottom)/2}',
                      group='0', condim='3', rgba='.38 .51 .42 1',
                      friction='1 .005 .0001')

    if terrain == 'gap':
        left, right = EDGE - size/2, EDGE + size/2
        slab('entry', 0., left, -.6, 0.)
        slab('trench', left, right, -.8, -.50)
        slab('exit', right, 8., -.6, 0.)
    else:
        slab('floor', 0., 8., -.30, 0.)
        slab('platform', EDGE, 8., 0., size)
    map_path = directory / f'{name}.xml'
    ET.ElementTree(root).write(map_path, encoding='utf-8')
    return shared.MapSpec(map_path, minimum_box_half_thickness=0.)


def build_scene(directory, sizes):
    robot = directory / 'robot.xml'
    shared.prepare_robot(robot)
    add_depth_camera(robot, pos=CAMERA_POS, quat=CAMERA_QUAT, fovy=CAMERA_FOVY)
    maps = {name: build_map(directory, name, cm/100) for name, cm in sizes.items()}
    return shared.compose_scene(robot, maps, directory / 'scene.xml', robot_body_name='base_link')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--terrain', choices=('gap', 'platform'), default='gap')
    parser.add_argument('--size-cm', type=float)
    parser.add_argument('--onnx', type=Path, default=DEFAULT_ONNX)
    parser.add_argument('--gui-port', type=int, default=8773)
    parser.add_argument('--no-open-browser', action='store_true')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--duration', type=float, default=0.)
    parser.add_argument('--vx', type=float, default=.50, help='headless 前进指令')
    args = parser.parse_args()
    sizes = MAX_SIZE_CM.copy()
    maximum = sizes[args.terrain]
    cm = maximum if args.size_cm is None else args.size_cm
    if not MIN_SIZE_CM <= cm <= maximum:
        parser.error(f'--size-cm 必须在 {MIN_SIZE_CM}～{maximum} 之间')
    if not args.onnx.is_file():
        parser.error(f'找不到 ONNX: {args.onnx}')
    sizes[args.terrain] = cm
    labels = {'gap': '沟壑', 'platform': '高台'}
    if args.headless:
        scene_sizes = {args.terrain: cm}
    else:
        variants = {
            name: {
                size: f'{name}_{index}'
                for index, size in enumerate(sorted(
                    set(range(MIN_SIZE_CM, maximum + 1, SIZE_STEP_CM)) | {sizes[name]}
                ))
            }
            for name, maximum in MAX_SIZE_CM.items()
        }
        scene_sizes = {key: size for options in variants.values() for size, key in options.items()}
    with tempfile.TemporaryDirectory(prefix='dog27-obstacle-') as tmp:
        scene = build_scene(Path(tmp), scene_sizes)
        model = mujoco.MjModel.from_xml_path(str(scene))
    spawn = (3., 4., .50, 0.)
    player = VisionPlayer(model, args.onnx, spawn, contract=VISION_CONTRACT,
                          camera_pos=CAMERA_POS, camera_quat_wxyz=CAMERA_QUAT,
                          camera_fovy=CAMERA_FOVY)
    runtime = None
    try:
        if player.depth_lags != DEPTH_HISTORY_LAGS:
            raise ValueError('联合 Student 需要 4 帧深度历史')
        if not args.headless:
            port = shared.available_gui_port(args.gui_port)
            config = shared.make_runtime_config(gui=True, title='Dog27 Student · 沟壑与高台',
                maps=labels, map_spawns={name: {'position': spawn[:3], 'quaternion': (1., 0., 0., 0.)}
                                         for name in labels},
                kp=80., kd=2., torque_limit=60., initial_position=spawn[:3],
                command=(.50, .25, .60, .4), port=port, open_browser=False,
                render={'width': 960, 'height': 640, 'fps': 30})
            config['runtime_ui'].update(camera_distance=2.8, camera_azimuth=105, camera_elevation=-25)
            config['runtime_ui']['default_map'] = args.terrain
            schema = deepcopy(DEFAULT_SCHEMA)
            for name, label in (('gap', '沟壑宽度'), ('platform', '高台高度')):
                schema['commands'].append([
                    SIZE_KEYS[name], f'{label} (cm)', MIN_SIZE_CM,
                    MAX_SIZE_CM[name], SIZE_STEP_CM,
                ])
            config['runtime_parameter_schema'] = schema
            config['runtime_parameters'] = {SIZE_KEYS[name]: size for name, size in sizes.items()}
            runtime = shared.RuntimeControl(config, map_names=list(scene_sizes), base_body_name='base_link')

            def activate_map(variant):
                with runtime.model_lock:
                    runtime.maps.activate(model, player.data, variant)
                    # Exclude inactive geometry from depth as well as contacts.
                    for key, group in runtime.maps.groups.items():
                        model.geom_group[group['ids']] = 0 if key == variant else 5
                    player.reset()

            active_terrain = args.terrain
            activate_map(variants[active_terrain][sizes[active_terrain]])
            runtime.pending_map = None
            runtime.panel.html += LEFT_DEPTH_HTML
            print(f'[GUI] {runtime.panel.url} | W/S 前后 A/D 横移 Q/E 转向 | 松手归零', flush=True)
            if not args.no_open_browser:
                runtime.panel.open_browser()
        print(f'[ONNX] {args.onnx} | {args.terrain} {cm:g} cm', flush=True)
        duration = args.duration or (5. if args.headless else 0.)
        deadline = time.monotonic()
        tick = 0
        command = np.array([np.clip(args.vx, -.45, .75), 0., 0.], np.float32)
        while (runtime is None or runtime.is_running()) and (not duration or tick*shared.POLICY_DT < duration):
            if runtime:
                runtime.update_command()
                c = config['command']
                command[:] = np.clip([c['linear_x'], c['linear_y'], c['yaw']],
                                     [-.45, -.30, -.80], [.75, .30, .80])
                requested_map = runtime.pending_map
                runtime.pending_map = None
                if requested_map in labels:
                    active_terrain = requested_map
                with runtime.panel.lock:
                    requested_size = runtime.panel.state[SIZE_KEYS[active_terrain]]
                options = variants[active_terrain]
                active_size = min(options, key=lambda size: abs(size - requested_size))
                variant = options[active_size]
                switched = variant != runtime.maps.active_map
                if switched:
                    activate_map(variant)
                    print(f'[地形] {labels[active_terrain]} {active_size:g} cm', flush=True)
                reset = runtime.consume_reset()
                if switched or reset:
                    with runtime.panel.lock:
                        runtime.panel.pressed_keys.clear()
                    if not switched:
                        player.reset()
                    command.fill(0.)
            player.step(command)
            if not player.finite():
                raise RuntimeError('仿真出现非有限状态')
            if runtime:
                runtime._publish_frame(model, player.data)
                if tick % 2 == 0:
                    gray = np.uint8(255*np.clip((.75-player.frame[0,0])/.70, 0., 1.))
                    with runtime.panel.lock:
                        runtime.panel.state['student_depth'] = b64encode(gray.tobytes()).decode('ascii')
            if tick % 50 == 0:
                print(f't={tick*shared.POLICY_DT:.1f}s pos={player.data.qpos[:3].round(3)} cmd={command}', flush=True)
            tick += 1
            if runtime:
                deadline += shared.POLICY_DT
                delay = deadline - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                elif delay < -shared.POLICY_DT:
                    deadline = time.monotonic()
        print(f'[final] pos={player.data.qpos[:3].round(3)}', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if runtime:
            runtime.close()
        player.close()


if __name__ == '__main__':
    main()
