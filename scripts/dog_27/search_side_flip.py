"""Search and independently replay a Dog27 side-flip trajectory in MJLab."""

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from torch.nn.functional import interpolate

from src.assets.robots.dog27.pose import LEG_ORDER
from src.tasks.velocity.config.dog27.side_flip.side_flip_env_cfg import (
    dog27_side_flip_env_cfg,
    dog27_side_flip_runner_cfg,
)
from src.tasks.velocity.rl import VelocityOnPolicyRunner

KNOTS = 21
ACTION_SECONDS = 1.6
ROLLOUT_SECONDS = 2.7
STANDING_SECONDS = 0.6


def make_env(num_envs, device, seed, *, boosted=False):
    cfg = dog27_side_flip_env_cfg(play=True)
    if boosted:
        thigh = cfg.scene.entities['robot'].articulation.actuators[1]
        thigh.effort_limit *= 1.30
        thigh.saturation_effort *= 1.30
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    # Preserve the task's failure and success checks while allowing the
    # rollout to retain its terminal pose and report the first impact.
    cfg.terminations.clear()
    cfg.metrics.clear()
    cfg.rewards = {'failure': cfg.rewards['failure']}
    return ManagerBasedRlEnv(cfg, device=device)


def prepare(env, vec):
    obs, _ = vec.reset()
    zero = torch.zeros_like(env.action_manager.action)
    for _ in range(round(STANDING_SECONDS / env.step_dt)):
        obs, _, _, _ = vec.step(zero)
    term = env.command_manager.get_term('side_roll')
    term.trigger(torch.arange(env.num_envs, device=env.device))
    return obs, term


def roll_momentum(robot):
    ids = robot.indexing.body_ids
    mass = robot.model.body_mass[:, ids, None]
    position = robot.body_com_pos_w
    velocity = robot.body_com_lin_vel_w
    center = (mass * position).sum(1, keepdim=True) / mass.sum(1, keepdim=True)
    linear = torch.cross(position - center, mass * velocity, dim=-1).sum(1)
    orientation = robot.body_com_quat_w
    omega = quat_apply_inverse(orientation, robot.body_com_ang_vel_w)
    angular = quat_apply(orientation, robot.model.body_inertia[:, ids] * omega).sum(1)
    axis = torch.zeros_like(linear)
    axis[:, 0] = 1.
    return ((linear + angular) * quat_apply(robot.root_link_quat_w, axis)).sum(1)


def score_rollout(env, vec, actions, takeoff=None):
    _, term = prepare(env, vec)
    hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    wheel_first = torch.zeros_like(hit)
    landed = torch.zeros_like(hit)
    turn = torch.zeros(env.num_envs, device=env.device)
    upright = torch.zeros_like(turn)
    airtime = torch.zeros_like(turn)
    rotation = torch.zeros_like(turn)
    zero = torch.zeros_like(env.action_manager.action)
    launch_momentum = torch.zeros_like(turn)
    flight_step = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    ids = torch.arange(env.num_envs, device=env.device)
    for step in range(round(ROLLOUT_SECONDS / env.step_dt)):
        if takeoff is None:
            action = actions[:, step] if step < actions.shape[1] else zero
        else:
            launched = term.launch_speed > 0.
            prefix = takeoff[step] if step < len(takeoff) else zero
            tail = actions[ids, flight_step.clamp_max(actions.shape[1] - 1)]
            tail = torch.where((flight_step < actions.shape[1])[:, None], tail, zero)
            action = torch.where(launched[:, None], tail, prefix)
            flight_step += launched
        vec.step(action)
        if takeoff is not None and step * env.step_dt <= 1.25:
            lift_off = ~launched & (term.launch_speed > 0.)
            launch_momentum = torch.where(lift_off, roll_momentum(env.scene['robot'].data), launch_momentum)
        sample = term._terms
        first_impact = sample['touchdown'] & ~hit
        rotation = torch.where(~hit, torch.maximum(rotation, term.rotation), rotation)
        turn = torch.where(first_impact, term.landing_turn, turn)
        airtime = torch.where(~hit, term.flight_time, airtime)
        gravity = env.scene['robot'].data.projected_gravity_b[:, 2]
        upright = torch.where(first_impact, -gravity, upright)
        wheel_first |= first_impact & sample['standing_wheel_first'].bool()
        landed |= first_impact & (sample['landing'] > 0.)
        hit |= first_impact

    success = landed & term.completed & ~term.failed
    full_turn_settled = success & ((turn - math.tau).abs() <= math.radians(15.))
    effective_turn = torch.where(hit, turn, rotation)
    progress = (effective_turn / math.tau).clamp(0., 1.)
    near_full = (1. - (effective_turn / math.tau - 1.).abs()).clamp(0., 1.)
    score = (
        2.0 * progress + 4.0 * near_full.square()
        + 0.75 * (term.launch_speed / 2.6).clamp(0., 1.)
        + 0.30 * (term.launch_spin / 12.).clamp(0., 1.)
        + wheel_first * near_full.square() * (0.2 + 0.7 * upright.clamp(0., 1.))
        + 3.0 * landed + 8.0 * success + 8.0 * full_turn_settled
    )
    return {
        'score': score, 'turn_rad': turn, 'airtime_s': airtime, 'touchdown': hit,
        'launch_com_vz_m_s': term.launch_speed.clone(), 'wheel_first': wheel_first,
        'landed': landed, 'success': success, 'full_turn_settled': full_turn_settled,
        **({'launch_lx_kg_m2_s': launch_momentum} if takeoff is not None else {}),
    }


def expand(knots, steps):
    return interpolate(knots.transpose(1, 2), size=steps, mode='linear', align_corners=True).transpose(1, 2)


def dog27_template_order(env):
    names = tuple(f'{leg}_{joint}_joint' for leg in LEG_ORDER for joint in ('hip', 'thigh', 'calf'))
    return [names.index(name) for name in env.action_manager.get_term('joint_pos').target_names]


def seed_actions(env, vec, checkpoints, steps):
    center = torch.zeros((KNOTS, env.action_manager.action.shape[1]), device=env.device)
    # Symmetric crouch, extension, and return to the default pose.
    pattern = center.new_tensor([0., .5, -1., 0., -.5, 1., 0., -.5, 1., 0., .5, -1.])[dog27_template_order(env)]
    center[1:6] = 0.55 * pattern
    center[7:11] = -0.85 * pattern
    seeds = [expand(center[None], steps)[0]]
    if checkpoints:
        runner = VelocityOnPolicyRunner(vec, asdict(dog27_side_flip_runner_cfg()), device=env.device)
        for checkpoint in checkpoints:
            runner.load(str(checkpoint), load_cfg={'actor': True}, strict=True, map_location=env.device)
            policy = runner.get_inference_policy(device=env.device)
            obs, _ = prepare(env, vec)
            controls = []
            for _ in range(steps):
                action = policy(obs).clamp(-1., 1.)
                controls.append(action[0].clone())
                obs, _, _, _ = vec.step(action)
            seeds.append(torch.stack(controls))
    return torch.stack(seeds)


def seed_flight(env, vec, checkpoints, takeoff, steps):
    if not checkpoints:
        return []

    runner = VelocityOnPolicyRunner(vec, asdict(dog27_side_flip_runner_cfg()), device=env.device)
    seeds = []
    ids = torch.arange(env.num_envs, device=env.device)
    for checkpoint in checkpoints:
        runner.load(str(checkpoint), load_cfg={'actor': True}, strict=True, map_location=env.device)
        policy = runner.get_inference_policy(device=env.device)
        obs, term = prepare(env, vec)
        zero = torch.zeros_like(env.action_manager.action)
        controls = zero.new_zeros((env.num_envs, steps, zero.shape[1]))
        flight_step = torch.zeros_like(ids)
        hit = torch.zeros_like(ids, dtype=torch.bool)
        roll = zero.new_zeros(env.num_envs)
        for step in range(round(2.15 / env.step_dt)):
            launched = term.launch_speed > 0.
            record = launched & (flight_step < steps)
            action = policy(obs).clamp(-1., 1.)
            controls[ids[record], flight_step[record]] = action[record]
            flight_step += launched
            prefix = takeoff[step] if step < len(takeoff) else zero
            obs, _, _, _ = vec.step(torch.where(launched[:, None], action, prefix))
            impact = term._terms['touchdown'] & ~hit
            roll = torch.where(impact, term.landing_turn, roll)
            hit |= impact
        seeds.append(controls[roll.argmax()])
        print(f'Policy flight seed {checkpoint.name}: {torch.rad2deg(roll.max()):.1f} deg', flush=True)
    return seeds


def search(env, vec, args, takeoff=None):
    steps = round(ACTION_SECONDS / env.step_dt)
    if takeoff is None:
        seeds = seed_actions(env, vec, args.checkpoint, steps)
        knot_count = KNOTS
    else:
        knot_count = 13
        steps = round(0.9 / env.step_dt)
        tuck = takeoff.new_tensor([0., .35, -.8, 0., -.35, .8, 0., -.35, .8, 0., .35, -.8])[dog27_template_order(env)]
        knots = takeoff.new_zeros((4, knot_count, takeoff.shape[1]))
        knots[1, :3] = tuck
        knots[2, :5] = tuck
        knots[3, :6] = tuck
        seeds = expand(knots, steps)
        learned = seed_flight(env, vec, args.checkpoint, takeoff, steps)
        if learned:
            seeds = torch.cat((seeds, torch.stack(learned)))
    generator = torch.Generator(device=env.device).manual_seed(args.seed)
    elite_count = max(4, env.num_envs // 12)
    best = None
    best_score = -math.inf
    mean = torch.zeros((knot_count, seeds.shape[-1]), device=env.device)
    spread = torch.full_like(mean, 0.22)
    for iteration in range(args.iterations):
        noise = torch.randn((env.num_envs, *mean.shape), generator=generator, device=env.device)
        knots = mean + noise * spread
        if iteration == 0:
            groups = torch.arange(env.num_envs, device=env.device) % len(seeds)
            baseline = seeds[groups]
        else:
            baseline = best
        candidates = (baseline + expand(knots, steps)).clamp(-1., 1.)
        candidates[:len(seeds)] = seeds
        if best is not None:
            candidates[-1] = best

        result = score_rollout(env, vec, candidates, takeoff)
        scores, ids = result['score'].topk(elite_count)
        elite = candidates[ids]
        if scores[0].item() > best_score:
            best_score = scores[0].item()
            best = elite[0].clone()
        residual = expand(elite - best, knot_count)
        mean.copy_(0.65 * residual.mean(0))
        spread.lerp_(residual.std(0).clamp_min(0.06), 0.30)
        print_summary(f'iteration {iteration + 1} best', result, ids[0])
        if takeoff is not None:
            print(f'Max first-contact roll: {torch.rad2deg(result["turn_rad"].max()):.1f} deg', flush=True)
        if result['full_turn_settled'].any().item():
            break
    return best


def print_summary(label, result, idx):
    print(
        f'{label} | score {result["score"][idx]:.2f} | '
        f'turn {torch.rad2deg(result["turn_rad"][idx]):.1f} deg | '
        f'flight {result["airtime_s"][idx]:.3f} s | '
        f'COM launch {result["launch_com_vz_m_s"][idx]:.2f} m/s | '
        f'wheel first {bool(result["wheel_first"][idx])} | '
        f'landed {bool(result["landed"][idx])} | settled {bool(result["success"][idx])}',
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, action='append', default=[])
    parser.add_argument('--num-envs', type=int, default=192)
    parser.add_argument('--iterations', type=int, default=24)
    parser.add_argument('--seed', type=int, default=1206)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--takeoff', type=Path, help='Lock the combined takeoff from a takeoff search archive.')
    parser.add_argument('--boosted', action='store_true', help='Search with the boosted actuator limits.')
    args = parser.parse_args()
    seed_count = len(args.checkpoint) + (4 if args.takeoff else 1)
    if args.iterations < 1 or args.num_envs <= seed_count:
        parser.error('Use at least one iteration and four environments, with room for all seed checkpoints.')
    if args.takeoff and (args.replay or args.boosted):
        parser.error('Use --takeoff for a new search with nominal actuator limits.')

    replay_envs = min(args.num_envs, 16)
    takeoff = None
    with torch.inference_mode():
        if args.takeoff:
            with np.load(args.takeoff, allow_pickle=False) as data:
                takeoff = torch.as_tensor(data['actions'][2], device=args.device)
                takeoff_dt = float(data['step_dt'])
        if args.replay:
            with np.load(args.replay, allow_pickle=False) as data:
                actions = torch.as_tensor(data['actions'], device=args.device)
                expected_dt = float(data['step_dt'])
                args.boosted |= bool(data.get('boosted', False))
                if 'takeoff_actions' in data:
                    takeoff = torch.as_tensor(data['takeoff_actions'], device=args.device)
        else:
            env = make_env(args.num_envs, args.device, args.seed, boosted=args.boosted)
            try:
                vec = RslRlVecEnvWrapper(env, clip_actions=1.)
                if args.takeoff and not math.isclose(takeoff_dt, env.step_dt, abs_tol=1e-8):
                    raise ValueError('Takeoff and simulation must use the same control period.')
                actions = search(env, vec, args, takeoff)
                expected_dt = env.step_dt
            finally:
                env.close()
        env = make_env(replay_envs, args.device, args.seed, boosted=args.boosted)
        try:
            if not math.isclose(expected_dt, env.step_dt, abs_tol=1e-8):
                raise ValueError(f'Trajectory step_dt is {expected_dt}, environment uses {env.step_dt}.')
            action_dim = env.action_manager.action.shape[1]
            if actions.ndim != 2 or actions.shape[1] != action_dim or not actions.isfinite().all():
                raise ValueError(f'Trajectory must contain finite actions of shape (steps, {action_dim}).')
            vec = RslRlVecEnvWrapper(env, clip_actions=1.)
            result = score_rollout(env, vec, actions[None].expand(replay_envs, -1, -1), takeoff)
            print_summary('independent replay best', result, result['score'].argmax())
            print(
                f'Verified full side flips (within 15 deg and settled): '
                f'{result["full_turn_settled"].sum().item()}/{replay_envs}',
                flush=True,
            )
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                prefix = {} if takeoff is None else {'takeoff_actions': takeoff.cpu().numpy()}
                np.savez_compressed(
                    args.output, actions=actions.cpu().numpy(), step_dt=env.step_dt, boosted=args.boosted,
                    **prefix,
                    **{name: value.cpu().numpy() for name, value in result.items()},
                )
        finally:
            env.close()


if __name__ == '__main__':
    main()
