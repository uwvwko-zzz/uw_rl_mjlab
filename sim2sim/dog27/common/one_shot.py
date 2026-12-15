"""Shared player for triggered Dog27 actions."""

import argparse
from dataclasses import asdict
from pathlib import Path
import time

from sim2sim.dog27.common import player as shared

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from runtime_control import ActionSpec

from src.tasks.velocity.rl import VelocityOnPolicyRunner

DISPLAY_STYLE = """<style>
.parameter-grid, aside, main > p.keys,
.actions button[onclick="action('push')"],
.actions button[onclick="action('nominal')"],
.actions button[onclick="action('randomize')"],
.actions button[onclick="action('stop')"] {display:none}
.layout {grid-template-columns:minmax(0,1fr)}
</style>"""


def parse_demo_args(description, checkpoint, port, *, configure_parser=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", "--pt", type=Path, default=checkpoint)
    parser.add_argument("--device")
    parser.add_argument("--gui-port", type=int, default=port)
    parser.add_argument("--no-open-browser", action="store_true")
    if configure_parser is not None:
        configure_parser(parser)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"找不到模型 {args.checkpoint}，请用 --checkpoint 指定 PT")
    return args


def run_one_shot_demo(args, cfg, agent, *, command_name, camera_azimuth, keep_terminations=False):
    cfg.scene.num_envs = 1
    if not keep_terminations:
        cfg.terminations.clear()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        vec = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = VelocityOnPolicyRunner(vec, asdict(agent), device=device)
        runner.load(
            str(args.checkpoint.resolve()),
            load_cfg={"actor": True},
            strict=True,
            map_location=device,
        )
        policy = runner.get_inference_policy(device=device)
        term = env.command_manager.get_term(command_name)
        action_key = f"{command_name}_once"
        env_id = term.start_step.new_zeros(1)
        model = env.sim.mj_model
        display = mujoco.MjData(model)
        spawn = cfg.scene.entities["robot"].init_state.pos
        config = shared.make_runtime_config(
            gui=True,
            title=term.gui_title,
            maps={},
            map_spawns={},
            kp=80.0,
            kd=2.0,
            torque_limit=60.0,
            initial_position=spawn,
            command=(0.0, 0.0, 0.0, spawn[2]),
            port=shared.available_gui_port(args.gui_port),
            open_browser=False,
            render={"width": 960, "height": 640, "fps": 30},
            actions=[ActionSpec(action_key, term.gui_button, "h")],
        )
        config["runtime_ui"].update(
            camera_distance=2.3,
            camera_azimuth=camera_azimuth,
            camera_elevation=-18.0,
        )
        with shared.RuntimeControl(config, map_names=[], base_body_name="base_link") as runtime:
            runtime.panel.html += DISPLAY_STYLE
            print(
                f"[GUI] {runtime.panel.url} | H {term.gui_button} | {args.checkpoint.name}",
                flush=True,
            )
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
                    elif action_key in actions:
                        if term.start_step[0].item() < 0:
                            term.trigger(env_id)
                            print(f"[H] 已触发「{term.gui_button}」", flush=True)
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
