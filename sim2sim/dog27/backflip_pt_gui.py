"""Manually trigger a Dog27 backflip from a PyTorch checkpoint in mjlab."""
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

from src.tasks.velocity.config.dog27.backflip_env_cfg import (
    dog27_backflip_env_cfg, dog27_backflip_runner_cfg, flip_state,
)
from src.tasks.velocity.config.dog27.backflip_reference_env_cfg import (
    dog27_backflip_reference_env_cfg, dog27_backflip_reference_runner_cfg,
)
from src.tasks.velocity.config.dog27.backflip_ppo_env_cfg import (
    dog27_backflip_ppo_env_cfg, dog27_backflip_ppo_runner_cfg,
)
from src.tasks.velocity.rl import VelocityOnPolicyRunner

DEFAULT_CHECKPOINT = ROOT / 'artifacts/dog27_backflip/reference_pushoff/model_1400.pt'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--variant', choices=('pitch14', 'reference', 'standard', 'ppo'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--gui-port', type=int, default=8777)
    parser.add_argument('--no-open-browser', action='store_true')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'找不到权重 {args.checkpoint}')

    variant = args.variant
    if variant is None:
        variant = 'reference' if args.checkpoint == DEFAULT_CHECKPOINT else 'pitch14'
    if variant == 'ppo':
        from greeting_gui import run_one_shot_demo

        run_one_shot_demo(
            args, dog27_backflip_ppo_env_cfg(play=True), dog27_backflip_ppo_runner_cfg(),
            command_name='side_roll', camera_azimuth=90.,
        )
        return
    if variant == 'reference':
        cfg, agent = dog27_backflip_reference_env_cfg(play=True), dog27_backflip_reference_runner_cfg()
    else:
        cfg = dog27_backflip_env_cfg(play=True, pitch14=variant == 'pitch14')
        agent = dog27_backflip_runner_cfg()
    cfg.scene.num_envs = 1
    # Keep the full landing visible and let the user choose when to reset.
    cfg.terminations.clear()
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    vec = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    try:
        runner = VelocityOnPolicyRunner(vec, asdict(agent), device=env.device)
        runner.load(str(args.checkpoint.resolve()), load_cfg={'actor': True},
                    strict=True, map_location=env.device)
        policy = runner.get_inference_policy(device=env.device)
        model = env.sim.mj_model
        display = mujoco.MjData(model)
        spawn = cfg.scene.entities['robot'].init_state.pos
        config = shared.make_runtime_config(
            gui=True, title='Dog27 后空翻 PT 测试', maps={}, map_spawns={},
            kp=80., kd=2., torque_limit=50., initial_position=spawn,
            command=(0., 0., 0., spawn[2]), port=shared.available_gui_port(args.gui_port),
            open_browser=False, render={'width': 960, 'height': 640, 'fps': 30},
            actions=[ActionSpec('backflip_h', '后空翻', 'h')],
        )
        config['runtime_ui'].update(camera_distance=2.6, camera_azimuth=90., camera_elevation=-15.)
        with shared.RuntimeControl(config, map_names=[], base_body_name='base_link') as runtime:
            runtime.panel.html += '''<style>
.parameter-grid, aside, main > p.keys,
.actions button[onclick="action('push')"], .actions button[onclick="action('nominal')"],
.actions button[onclick="action('randomize')"], .actions button[onclick="action('stop')"] {display:none}
.layout {grid-template-columns:minmax(0,1fr)}
</style>'''
            if not args.no_open_browser:
                runtime.panel.open_browser()
            print(f'[GUI] {runtime.panel.url} | H 后空翻 | 重置后可再次触发 | {args.checkpoint.name}', flush=True)
            with torch.inference_mode():
                obs, _ = vec.reset()
                state = flip_state(env)
                state.start.fill_(torch.inf)
                fired = False
                deadline = time.monotonic()
                while runtime.is_running():
                    runtime.update_command()
                    actions = runtime.consume_actions()
                    if runtime.consume_reset():
                        obs, _ = vec.reset()
                        state.start.fill_(torch.inf)
                        fired = False
                        print('[reset] 等待 H 指令', flush=True)
                    if 'backflip_h' in actions and not fired:
                        # Trigger on the next observation so idle history stays intact.
                        state.start.copy_((env.episode_length_buf + 1) * env.step_dt)
                        fired = True
                        print('[H] 已触发后空翻', flush=True)
                    obs, _, _, _ = vec.step(policy(obs))
                    display.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
                    runtime._publish_frame(model, display)
                    deadline = max(deadline + env.step_dt, time.monotonic())
                    time.sleep(max(0., deadline - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        vec.close()


if __name__ == '__main__':
    main()
