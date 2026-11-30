"""用浏览器回放 Dog27 打招呼 PT 策略。"""

import argparse
from dataclasses import asdict
from pathlib import Path
import time

from gap_teacher_gui import ROOT, shared

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from runtime_control import ActionSpec

from src.tasks.velocity.config.dog27.greeting_env_cfg import (
    dog27_greeting_env_cfg,
    dog27_greeting_runner_cfg,
)
from src.tasks.velocity.rl import VelocityOnPolicyRunner

DEFAULT_CHECKPOINT = ROOT / 'logs/rsl_rl/dog27_greeting/2026-11-30_11-13-16/model_800.pt'
GREETING_ACTION = 'greeting_once'
DISPLAY_STYLE = """<style>
.parameter-grid, aside, main > p.keys,
.actions button[onclick="action('push')"],
.actions button[onclick="action('nominal')"],
.actions button[onclick="action('randomize')"],
.actions button[onclick="action('stop')"] {display:none}
.layout {grid-template-columns:minmax(0,1fr)}
</style>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', '--pt', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--device')
    parser.add_argument('--gui-port', type=int, default=8777)
    parser.add_argument('--no-open-browser', action='store_true')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'找不到模型 {args.checkpoint}，请用 --checkpoint 指定 PT')

    cfg = dog27_greeting_env_cfg(play=True)
    cfg.scene.num_envs = 1
    cfg.terminations.clear()
    agent = dog27_greeting_runner_cfg()
    device = args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        vec = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = VelocityOnPolicyRunner(vec, asdict(agent), device=device)
        runner.load(str(args.checkpoint.resolve()), load_cfg={'actor': True},
                    strict=True, map_location=device)
        policy = runner.get_inference_policy(device=device)
        term = env.command_manager.get_term('greeting')
        env_id = term.start_step.new_zeros(1)
        model = env.sim.mj_model
        display = mujoco.MjData(model)
        spawn = cfg.scene.entities['robot'].init_state.pos
        config = shared.make_runtime_config(
            gui=True, title='Dog27 打招呼', maps={}, map_spawns={},
            kp=80., kd=2., torque_limit=60., initial_position=spawn,
            command=(0., 0., 0., spawn[2]), port=shared.available_gui_port(args.gui_port),
            open_browser=False, render={'width': 960, 'height': 640, 'fps': 30},
            actions=[ActionSpec(GREETING_ACTION, '打一次招呼', 'h')],
        )
        config['runtime_ui'].update(camera_distance=2.3, camera_azimuth=125., camera_elevation=-18.)
        with shared.RuntimeControl(config, map_names=[], base_body_name='base_link') as runtime:
            runtime.panel.html += DISPLAY_STYLE
            print(f'[GUI] {runtime.panel.url} | H 打一次招呼 | {args.checkpoint.name}', flush=True)
            if not args.no_open_browser:
                runtime.panel.open_browser()
            with torch.inference_mode():
                obs, _ = vec.reset()
                deadline = time.monotonic()
                while runtime.is_running():
                    runtime.update_command()
                    actions = runtime.consume_actions()
                    if runtime.consume_reset():
                        obs, _ = vec.reset()
                    elif GREETING_ACTION in actions:
                        if term.start_step[0].item() < 0:
                            term.trigger(env_id)
                            print('[H] 已触发打招呼', flush=True)
                    obs, _, _, _ = vec.step(policy(obs))
                    display.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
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
