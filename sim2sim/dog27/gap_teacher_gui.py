"""Play a privileged Dog27 gap checkpoint with the Dog27 browser keyboard panel."""
import argparse
import os
from pathlib import Path
import sys
import time
from copy import deepcopy
from dataclasses import asdict
from base64 import b64encode

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from runtime_control.runtime import DEFAULT_SCHEMA
from runtime_control import ActionSpec

from sim2sim.dog27 import player as shared
from sim2sim.dog27.depth_panel import DEPTH_HTML
from src.tasks.velocity.rl import VelocityOnPolicyRunner
from src.tasks.velocity.config.dog27.gap_platform.gap_env_cfg import dog27_gap_teacher_env_cfg, dog27_gap_teacher_runner_cfg
from src.tasks.velocity.config.dog27.gap_platform.mdp.gap import MAX_WIDTH, MIN_WIDTH, TEACHER_MAX_WIDTH

DEFAULT_CHECKPOINT = ROOT / 'artifacts/dog27_gap_teacher/60cm_recovery/model_3100.pt'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--width-cm', type=float, default=MAX_WIDTH * 100,
                        help='Width of the trench in centimetres')
    parser.add_argument('--device', default=None)
    parser.add_argument('--gui-port', type=int, default=8771)
    parser.add_argument('--no-open-browser', action='store_true')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'找不到模型: {args.checkpoint}')
    width = args.width_cm / 100
    if not MIN_WIDTH <= width <= TEACHER_MAX_WIDTH:
        parser.error(f'--width-cm 必须在 {MIN_WIDTH*100:g}～{TEACHER_MAX_WIDTH*100:g} 之间')

    env_cfg = dog27_gap_teacher_env_cfg(play=True)
    env_cfg.scene.terrain.terrain_generator.sub_terrains['gap'].fixed_width = width
    run_keyboard_gui(env_cfg, dog27_gap_teacher_runner_cfg(), args,
                     title=f'Dog27 沟壑 Teacher · {args.width_cm:g} cm',
                     forward_speed=.40)


def run_keyboard_gui(env_cfg, agent, args, *, title, forward_speed, student=False,
                     terrain_height_slider=None, posture_toggle: ActionSpec | None = None,
                     longitudinal_limit: float | None = None):
    env_cfg.scene.num_envs = 1
    device = args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    vec = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    try:
        if student:
            from rsl_rl.models import CNNModel
            params = {k: v for k, v in asdict(agent.actor).items()
                      if k != 'class_name' and not k.startswith('rnn_')}
            sample, _ = vec.reset()
            policy = CNNModel(sample, {'student': ['actor', 'depth']},
                              'student', vec.num_actions, **params).to(device)
            saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
            policy.load_state_dict(saved['student_state_dict'], strict=True)
            policy.eval()
        else:
            runner = VelocityOnPolicyRunner(vec, asdict(agent), device=device)
            runner.load(str(args.checkpoint.resolve()), load_cfg={'actor': True},
                        strict=True, map_location=device)
            policy = runner.get_inference_policy(device=device)
        model = env.sim.mj_model
        data = mujoco.MjData(model)
        port = shared.available_gui_port(args.gui_port)
        config = shared.make_runtime_config(
            gui=True, title=title,
            maps={}, map_spawns={}, kp=80., kd=2., torque_limit=60.,
            initial_position=(0., 0., .5), command=(forward_speed, .25, .60, .4),
            port=port, open_browser=False,
            render={'width': 960, 'height': 640, 'fps': 30},
            **({'actions': [posture_toggle]} if posture_toggle else {}),
        )
        config['runtime_ui'].update(camera_distance=2.8, camera_azimuth=105, camera_elevation=-25)
        longitudinal_range = (-.45, .75)
        schema = None
        if longitudinal_limit is not None or terrain_height_slider is not None:
            schema = deepcopy(DEFAULT_SCHEMA)
        if longitudinal_limit is not None:
            longitudinal_range = (-longitudinal_limit, longitudinal_limit)
            next(row for row in schema['commands'] if row[0] == 'linear_x')[3] = longitudinal_limit
        if terrain_height_slider is not None:
            initial_height, height_levels = terrain_height_slider
            heights = sorted(height_levels)
            schema['commands'].append([
                'terrain_height_cm', '台阶高度 (cm)', heights[0], heights[-1],
                heights[1] - heights[0],
            ])
            config['runtime_parameters'] = {'terrain_height_cm': initial_height}
            terrain = env.scene.terrain
        if schema is not None:
            config['runtime_parameter_schema'] = schema

        active_height = None
        term = env.command_manager.get_term('twist')
        posture = env.command_manager.get_term('posture') if posture_toggle else None
        mode = 0
        if posture is not None:
            posture.set_mode(mode)
        command = torch.zeros(3, device=device)
        # Apply the keyboard command before mjlab builds each policy observation.
        term._update_command = lambda *_a, **_kw: term.vel_command_b.copy_(command)
        with shared.RuntimeControl(config, map_names=[], base_body_name='base_link') as runtime:
            if student:
                runtime.panel.html += DEPTH_HTML
            if not args.no_open_browser:
                runtime.panel.open_browser()
            shortcut = f' | {posture_toggle.shortcut.upper()} {posture_toggle.label}' if posture_toggle else ''
            print(f'[GUI] {runtime.panel.url} | W/S 前后 A/D 横移 Q/E 转向 | 松手归零{shortcut}', flush=True)
            with torch.inference_mode():
                if terrain_height_slider is None:
                    obs, _ = vec.reset()
                deadline = time.monotonic()
                next_depth = deadline
                while runtime.is_running():
                    runtime.update_command()
                    c = config['command']
                    values = (c['linear_x'], c['linear_y'], c['yaw'])
                    limits = (longitudinal_range, (-.30, .30), (-.80, .80))
                    command[:] = torch.tensor(
                        [max(low, min(high, v)) for v, (low, high) in zip(values, limits)],
                        device=device)
                    reset = runtime.consume_reset()
                    if posture_toggle and posture_toggle.key in runtime.consume_actions():
                        mode = 1 - mode
                        posture.set_mode(mode)
                        print(f'[姿态] {"双后轮站立" if mode else "四轮站立"}', flush=True)
                    if terrain_height_slider is not None:
                        with runtime.panel.lock:
                            requested = runtime.panel.state['terrain_height_cm']
                            height = min(heights, key=lambda cm: abs(cm - requested))
                            runtime.panel.state['terrain_height_cm'] = height
                        if height != active_height:
                            terrain.terrain_levels.fill_(height_levels[height])
                            terrain.env_origins[:] = terrain.terrain_origins[
                                terrain.terrain_levels, terrain.terrain_types]
                            active_height = height
                            reset = True
                            print(f'[地形] 台阶高度 {height:g} cm', flush=True)
                    if reset:
                        with runtime.panel.lock:
                            runtime.panel.pressed_keys.clear()
                        command.zero_()
                        if posture is not None:
                            mode = 0
                            posture.set_mode(mode)
                        obs, _ = vec.reset()
                    obs, _, _, _ = vec.step(policy(obs))
                    data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
                    runtime._publish_frame(model, data)
                    deadline += env.step_dt
                    now = time.monotonic()
                    if student and now >= next_depth:
                        depth = obs['depth'][0, 0]
                        gray = ((.75 - depth) / .70).clamp(0., 1.).mul(255).to(torch.uint8)
                        encoded = b64encode(gray.cpu().numpy().tobytes()).decode('ascii')
                        with runtime.panel.lock:
                            runtime.panel.state['student_depth'] = encoded
                        next_depth = now + .10
                    if deadline > now:
                        time.sleep(deadline - now)
                    elif now - deadline > env.step_dt:
                        deadline = now
    except KeyboardInterrupt:
        pass
    finally:
        vec.close()


if __name__ == '__main__':
    main()
