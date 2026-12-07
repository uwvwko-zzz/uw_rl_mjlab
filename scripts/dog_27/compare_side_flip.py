"""Compare joint takeoff, tuck and landing searches in two actuator envelopes."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from mjlab.rl import RslRlVecEnvWrapper

from scripts.dog_27.search_side_flip import (
    dog27_template_order,
    make_env,
    print_summary,
    score_rollout,
)


def controls(parameters, dt, order):
    """Generate left/right leg targets with independent push timing."""
    p = parameters
    time = torch.arange(round(1.4 / dt), device=p.device)[None, :, None] * dt
    right = p.new_tensor([1., 0., 1., 0.])[None, None, :]
    push = 0.22 + 0.34 * p[:, None, 0:1] + (right - 0.5) * (p[:, None, 1:2] - 0.5) * 0.32
    tuck = push + 0.06 + 0.24 * p[:, None, 2:3]
    extend = tuck + 0.10 + 0.35 * p[:, None, 3:4]
    crouch = (time / 0.16).clamp(0., 1.) * (0.20 + 0.65 * p[:, None, 4:5])
    crouch = crouch * (1. + (right - 0.5) * (p[:, None, 9:10] - 0.5))
    extension = -(0.35 + 0.65 * p[:, None, 5:6])
    folded = 0.25 + 0.70 * p[:, None, 6:7]
    bent = torch.where(time < push, crouch, extension)
    bent = torch.where(time >= tuck, folded, bent)
    bent = torch.where(time >= extend, 0., bent)
    hip = (p[:, None, 7:8] - 0.5) * 1.6 * (time >= 0.10) * (time < extend)
    hip = hip + (p[:, None, 8:9] - 0.5) * (right - 0.5) * (time < tuck)
    thigh = p.new_tensor([0.5, -0.5, -0.5, 0.5]) * bent
    calf = p.new_tensor([-1., 1., 1., -1.]) * bent
    return torch.stack((hip, thigh, calf), dim=-1).flatten(2)[:, :, order].clamp(-1., 1.)


def rank(result):
    turn = result['turn_rad']
    proximity = (1. - (turn / math.tau - 1.).abs()).clamp_min(0.)
    return (
        4. * proximity + result['wheel_first'] * proximity.square()
        + 3. * result['landed'] + 6. * result['success'] + 8. * result['full_turn_settled']
    )


def compare(args, boosted, baseline):
    label = 'boosted' if boosted else 'nominal'
    env = make_env(args.num_envs, args.device, args.seed, boosted=boosted)
    try:
        vec = RslRlVecEnvWrapper(env, clip_actions=1.)
        generator = torch.Generator(device=env.device).manual_seed(args.seed)
        center = torch.full((1, 10), 0.5, device=env.device)
        spread = torch.full_like(center, 0.30)
        best_score = -math.inf
        best_actions = None
        best_parameters = center[0].clone()
        order = dog27_template_order(env)
        for i in range(args.iterations):
            noise = torch.randn((env.num_envs, 10), generator=generator, device=env.device)
            params = (center + spread * noise).clamp(0., 1.)
            params[-2] = best_parameters
            actions = controls(params, env.step_dt, order)
            if baseline is not None:
                if not math.isclose(baseline[1], env.step_dt, abs_tol=1e-8) or baseline[0].shape[1] != actions.shape[2]:
                    raise ValueError('Baseline timestep or number of joints differs from the simulation.')
                steps = len(baseline[0])
                if steps > actions.shape[1]:
                    actions = torch.nn.functional.pad(actions, (0, 0, 0, steps - actions.shape[1]))
                reference = torch.zeros_like(actions[0])
                reference[:steps] = baseline[0]
                neutral = controls(torch.full_like(center, 0.5), env.step_dt, order)[0]
                neutral = torch.nn.functional.pad(neutral, (0, 0, 0, actions.shape[1] - len(neutral)))
                half = env.num_envs // 2
                actions[:half] = (reference + 0.25 * (actions[:half] - neutral)).clamp(-1., 1.)
                actions[0] = reference
            if best_actions is not None:
                actions[-1] = best_actions
            result = score_rollout(env, vec, actions)
            scores = rank(result)
            winner = scores.argmax()
            if scores[winner].item() > best_score:
                best_score = scores[winner].item()
                best_actions = actions[winner].clone()
            candidates = scores[1:-1] if baseline is not None else scores[:-1]
            offset = int(baseline is not None)
            elites = params[candidates.topk(min(4, len(candidates))).indices + offset]
            best_parameters = elites[0].clone()
            center.lerp_(elites.mean(0, keepdim=True), 0.6)
            spread.lerp_(elites.std(0, keepdim=True).clamp_min(0.10), 0.35)
            print_summary(f'{label} round {i + 1}', result, winner)
            print(f'{label} max first contact {torch.rad2deg(result["turn_rad"].max()):.1f} deg', flush=True)
        dt = env.step_dt
    finally:
        env.close()

    replay = make_env(args.num_envs, args.device, args.seed, boosted=boosted)
    try:
        vec = RslRlVecEnvWrapper(replay, clip_actions=1.)
        result = score_rollout(replay, vec, best_actions.expand(args.num_envs, -1, -1))
        print(
            f'REPLAY {label}: max {torch.rad2deg(result["turn_rad"].max()):.1f} deg, '
            f'wheel first {int(result["wheel_first"].sum())}/{args.num_envs}, '
            f'full and settled {int(result["full_turn_settled"].sum())}/{args.num_envs}', flush=True,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output / f'{label}.npz', actions=best_actions.cpu().numpy(), step_dt=dt,
            boosted=boosted, **{key: value.cpu().numpy() for key, value in result.items()},
        )
    finally:
        replay.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-envs', type=int, default=16)
    parser.add_argument('--iterations', type=int, default=8)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=1206)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.num_envs < 6 or args.iterations < 1:
        parser.error('Use at least six environments and one iteration.')
    baseline = None
    if args.baseline:
        with np.load(args.baseline, allow_pickle=False) as data:
            baseline = torch.as_tensor(data['actions'], device=args.device), float(data['step_dt'])
    with torch.inference_mode():
        for boosted in (False, True):
            compare(args, boosted, baseline)


if __name__ == '__main__':
    main()
