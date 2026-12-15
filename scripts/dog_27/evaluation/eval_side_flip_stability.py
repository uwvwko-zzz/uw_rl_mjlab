"""Evaluate long zero-command idle and the position and heading after a side flip."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


import argparse
import math
from dataclasses import asdict

import torch
from mjlab.rl import RslRlVecEnvWrapper

from mjlab.envs import ManagerBasedRlEnv
from src.tasks.velocity.config.dog27.side_flip.side_flip_env_cfg import (
    dog27_side_flip_env_cfg,
    dog27_side_flip_runner_cfg,
    heading_angle,
)
from src.tasks.velocity.rl import VelocityOnPolicyRunner


def make_env(num_envs, device, seed):
    cfg = dog27_side_flip_env_cfg(play=True)
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    # Preserve the task's failure and success checks while allowing the
    # rollout to retain its terminal pose and report the first impact.
    cfg.terminations.clear()
    cfg.metrics.clear()
    cfg.rewards = {'failure': cfg.rewards['failure']}
    return ManagerBasedRlEnv(cfg, device=device)


def evaluate(env, vec, policy, idle_seconds):
    robot = env.scene['robot'].data
    term = env.command_manager.get_term('side_roll')
    obs, _ = vec.reset()
    peak_speed = torch.zeros(env.num_envs, device=env.device)
    peak_action_jump = torch.zeros_like(peak_speed)
    for step in range(round(idle_seconds / env.step_dt)):
        previous = env.action_manager.action.clone()
        action = policy(obs).clamp(-1., 1.)
        obs, _, _, _ = vec.step(action)
        if step * env.step_dt >= 2.:
            peak_speed = torch.maximum(peak_speed, robot.root_link_lin_vel_w[:, :2].norm(dim=1))
            peak_action_jump = torch.maximum(peak_action_jump, (action - previous).abs().amax(1))

    start_xy = robot.root_link_pos_w[:, :2].clone()
    start_heading = heading_angle(robot.root_link_quat_w)
    term.trigger(torch.arange(env.num_envs, device=env.device))
    hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    success = torch.zeros_like(hit)
    touch_xy = torch.full_like(peak_speed, float('nan'))
    touch_yaw = touch_xy.clone()
    end_xy = touch_xy.clone()
    end_yaw = touch_xy.clone()
    yaw_at_half_turn = touch_xy.clone()
    yaw_at_three_quarters = touch_xy.clone()
    for _ in range(round(2.9 / env.step_dt)):
        obs, _, _, _ = vec.step(policy(obs))
        xy = (robot.root_link_pos_w[:, :2] - start_xy).norm(dim=1)
        delta = heading_angle(robot.root_link_quat_w) - start_heading
        heading = torch.rad2deg(torch.atan2(delta.sin(), delta.cos()).abs())
        first_touch = term._terms['touchdown'] & ~hit
        airborne = ~hit & ~first_touch & ~term.failed
        half_turn = airborne & (term.rotation >= math.pi) & yaw_at_half_turn.isnan()
        three_quarters = airborne & (term.rotation >= 1.5 * math.pi) & yaw_at_three_quarters.isnan()
        yaw_at_half_turn[half_turn] = heading[half_turn]
        yaw_at_three_quarters[three_quarters] = heading[three_quarters]
        touch_xy[first_touch] = xy[first_touch]
        touch_yaw[first_touch] = heading[first_touch]
        hit |= first_touch
        first_success = term.completed & ~term.failed & ~success
        end_xy[first_success] = xy[first_success]
        end_yaw[first_success] = heading[first_success]
        success |= first_success

    return {
        'idle_peak_speed_mean_m_s': peak_speed.mean().item(),
        'idle_peak_speed_max_m_s': peak_speed.max().item(),
        'idle_peak_action_jump_mean': peak_action_jump.mean().item(),
        'idle_peak_action_jump_max': peak_action_jump.max().item(),
        'launched': int((term.launch_speed > 0.).sum()),
        'touched': int(hit.sum()),
        'stood_after_flip': int(success.sum()),
        'touch_xy_m': touch_xy.nanmean().item(),
        'touch_heading_deg': touch_yaw.nanmean().item(),
        'heading_at_180_deg': yaw_at_half_turn.nanmean().item(),
        'heading_at_270_deg': yaw_at_three_quarters.nanmean().item(),
        'end_xy_m': end_xy.nanmean().item(),
        'end_heading_deg': end_yaw.nanmean().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-envs', type=int, default=16)
    parser.add_argument('--idle-seconds', type=float, default=25.)
    parser.add_argument('--seed', type=int, default=1206)
    args = parser.parse_args()
    if args.num_envs < 1 or args.idle_seconds <= 2.:
        parser.error('Use at least one environment and more than two seconds of idle.')
    env = make_env(args.num_envs, args.device, args.seed)
    try:
        agent = dog27_side_flip_runner_cfg()
        vec = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = VelocityOnPolicyRunner(vec, asdict(agent), device=env.device)
        for path in args.checkpoints:
            runner.load(str(path), load_cfg={'actor': True}, strict=True, map_location=env.device)
            with torch.inference_mode():
                result = evaluate(env, vec, runner.get_inference_policy(device=env.device), args.idle_seconds)
            print(f'{path} ({env.num_envs} environments): {result}', flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
