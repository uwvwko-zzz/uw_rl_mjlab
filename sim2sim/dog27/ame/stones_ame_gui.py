"""用浏览器 GUI 演示 Dog27 AME 随机梅花桩 PT 策略。"""

import os
import sys
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


import argparse
from copy import deepcopy
from dataclasses import asdict
from math import atan2, cos, sin
import time

from sim2sim.dog27.common import player as shared
from sim2sim.dog27.common.player import ROOT

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from runtime_control.runtime import DEFAULT_SCHEMA

from src.tasks.velocity.config.dog27.ame.env_cfg import dog27_ame_stones_env_cfg
from src.tasks.velocity.config.dog27.ame.mdp import stones_ame
from src.tasks.velocity.config.dog27.ame.rl_cfg import dog27_ame_stones_runner_cfg
from src.tasks.velocity.rl import VelocityOnPolicyRunner

DEFAULT_CHECKPOINT = ROOT / 'logs/dog_27/ame/model_5000.pt'
LEVELS = 8  # 与训练一致：难度 0～MAX_DIFFICULTY 每级一行
TOP_LEVEL = LEVELS - 1
LEVEL_KEY = 'stones_level'
OUTCOMES = {
    'stones_finished': '走完全程',
    'stepped_on_floor': '踩到地面',
    'stones_boundary': '出界',
    'fell_over': '摔倒',
    'illegal_contact': '非法接触',
    'time_out': '超时',
}


def make_scan_display(scene):
    """Add the scan outline to a model used only by the browser renderer."""
    spec = scene.spec.copy()
    outline = spec.worldbody.add_body(name='ame_scan_outline', mocap=True)
    half_x, half_y = (size / 2 for size in stones_ame.SCAN_SIZE)
    cyan = (0.05, 0.92, 1.0, 1.0)
    for x in (-half_x, half_x):
        outline.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, pos=(x, 0, 0), size=(.009, half_y, .009),
            rgba=(1.0, .78, .1, 1.0) if x > 0 else cyan, contype=0, conaffinity=0,
        )
    for y in (-half_y, half_y):
        outline.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, pos=(0, y, 0), size=(half_x, .009, .009),
            rgba=cyan, contype=0, conaffinity=0,
        )
    model = spec.compile()
    mocap_id = model.body('ame_scan_outline').mocapid[0]
    return model, mujoco.MjData(model), mocap_id


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='面板滑块切换难度等级：0 石头最大（约 42～48 cm），7 最小（约 20～30 cm）。'
               'W/S 前后，A/D 横移，Q/E 转向，松手归零；走完或失败后自动重置，'
               '多种布局时每次重置换一张。',
    )
    parser.add_argument('--checkpoint', '--pt', type=Path, default=DEFAULT_CHECKPOINT,
                        help='PT 模型路径')
    parser.add_argument('--level', type=int, choices=range(LEVELS), default=TOP_LEVEL,
                        help='初始难度等级')
    parser.add_argument('--layouts', type=int, choices=(1, 2), default=2,
                        help='每级随机布局数，重置时轮换；两者峰值内存都约 2.2 GB，'
                             '更多布局会明显抬高内存')
    parser.add_argument('--device', default=None)
    parser.add_argument('--gui-port', type=int, default=8779)
    parser.add_argument('--no-open-browser', action='store_true')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'找不到模型 {args.checkpoint}，请用 --checkpoint 指定 PT')

    cfg = dog27_ame_stones_env_cfg(play=True)
    cfg.scene.num_envs = 1
    # 播放配置只生成最高难度一行；这里恢复训练的全部 8 行，供滑块切换。每块地形约 180 个
    # geom，布局数增加会明显抬高内存峰值（4 种超过 3.5 GB，播放配置的 8 种在 14 GB 内存的
    # 机器上触发过 OOM），所以 curriculum 模式下只保留前几种布局。
    generator = cfg.scene.terrain.terrain_generator
    generator.num_rows = LEVELS
    generator.difficulty_range = (0.0, stones_ame.MAX_DIFFICULTY)
    generator.sub_terrains = dict(list(generator.sub_terrains.items())[:args.layouts])
    generator.num_cols = args.layouts
    agent = dog27_ame_stones_runner_cfg()
    device = args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        vec = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = VelocityOnPolicyRunner(vec, asdict(agent), device=device)
        runner.load(str(args.checkpoint.resolve()), load_cfg={'actor': True},
                    strict=True, map_location=device)
        policy = runner.get_inference_policy(device=device)
        term = env.command_manager.get_term('twist')
        terrain = env.scene.terrain
        model, display, scan_mocap = make_scan_display(env.scene)
        scan = env.scene[stones_ame.SCAN_NAME]
        schema = deepcopy(DEFAULT_SCHEMA)
        schema['commands'].append([LEVEL_KEY, '梅花桩难度等级 (0～7)', 0, TOP_LEVEL, 1])
        config = shared.make_runtime_config(
            gui=True, title='Dog27 AME 随机梅花桩 · 青框扫描范围 · 黄边朝前', maps={}, map_spawns={},
            kp=80., kd=2., torque_limit=60., initial_position=(0., 0., .5),
            command=(.30, .25, .60, .4), port=shared.available_gui_port(args.gui_port),
            open_browser=False, render={'width': 960, 'height': 640, 'fps': 30},
        )
        config['runtime_parameter_schema'] = schema
        config['runtime_parameters'] = {LEVEL_KEY: args.level}
        config['runtime_ui'].update(camera_distance=2.8, camera_azimuth=105, camera_elevation=-25)
        command = torch.zeros(3, device=device)
        # 键盘指令在 mjlab 组装每帧观测之前写入。
        term._update_command = lambda *_a, **_kw: term.vel_command_b.copy_(command)
        active_level = None
        with shared.RuntimeControl(config, map_names=[], base_body_name='base_link') as runtime:
            print(f'[GUI] {runtime.panel.url} | W/S 前后 A/D 横移 Q/E 转向 | 松手归零 | '
                  f'{args.checkpoint.name}', flush=True)
            if not args.no_open_browser:
                runtime.panel.open_browser()
            with torch.inference_mode():
                deadline = time.monotonic()
                while runtime.is_running():
                    runtime.update_command()
                    c = config['command']
                    command[:] = torch.tensor([
                        max(low, min(high, v)) for v, (low, high) in zip(
                            (c['linear_x'], c['linear_y'], c['yaw']),
                            ((-.45, .75), (-.30, .30), (-.80, .80)))], device=device)
                    with runtime.panel.lock:
                        requested = runtime.panel.state[LEVEL_KEY]
                        level = min(range(LEVELS), key=lambda v: abs(v - requested))
                        runtime.panel.state[LEVEL_KEY] = level
                    reset = runtime.consume_reset()
                    if level != active_level:
                        terrain.terrain_levels.fill_(level)
                        terrain.env_origins[:] = terrain.terrain_origins[
                            terrain.terrain_levels, terrain.terrain_types]
                        active_level = level
                        difficulty = stones_ame.MAX_DIFFICULTY * level / TOP_LEVEL
                        scan_z_offset = stones_ame.stone_height_jitter(difficulty) + .025
                        reset = True
                        print(f'[地形] 梅花桩等级 L{level} · 难度 '
                              f'{difficulty:.2f}', flush=True)
                    if reset:
                        with runtime.panel.lock:
                            runtime.panel.pressed_keys.clear()
                        command.zero_()
                        obs, _ = vec.reset()
                    obs, _, dones, extras = vec.step(policy(obs))
                    if dones[0]:
                        ended = [text for name, text in OUTCOMES.items()
                                 if extras['log'].get(f'Episode_Termination/{name}')]
                        progress = float(extras['log'].get('Episode_Metrics/stone_field_progress', 0.))
                        print(f'[回合] {"、".join(ended) or "结束"} · 场地进度 {progress:.0%}', flush=True)
                    display.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
                    # 将实际扫描平面投影到桩顶上方，忽略机身俯仰和横滚。
                    x, y, w, qx, qy, qz, deck_z = torch.cat((
                        scan.data.pos_w[0, :2], scan.data.quat_w[0],
                        terrain.env_origins[0, 2:3],
                    )).tolist()
                    half_yaw = .5 * atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
                    display.mocap_pos[scan_mocap] = (x, y, deck_z + scan_z_offset)
                    display.mocap_quat[scan_mocap] = (cos(half_yaw), 0, 0, sin(half_yaw))
                    runtime._publish_frame(model, display)
                    now = time.monotonic()
                    deadline = max(deadline + env.step_dt, now)
                    time.sleep(deadline - now)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == '__main__':
    main()
