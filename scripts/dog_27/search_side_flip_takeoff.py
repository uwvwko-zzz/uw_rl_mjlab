"""Optimize Dog27 push-off with contact-constrained MuJoCo shooting."""

import argparse
from pathlib import Path

import numpy as np
import torch
from mjlab.rl import RslRlVecEnvWrapper

from scripts.dog_27.search_side_flip import (
    expand,
    make_env,
    prepare,
    roll_momentum,
    seed_actions,
)


def rollout(env, vec, actions):
    _, term = prepare(env, vec)
    robot = env.scene['robot'].data
    wheels = env.scene['wheel_ground_contact']
    body = env.scene['nonwheel_ground_touch']
    supported = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    contacted_body = torch.zeros_like(supported)
    attempted = torch.zeros_like(supported)
    valid = torch.zeros_like(supported)
    speed = torch.zeros(env.num_envs, device=env.device)
    momentum = torch.zeros_like(speed)
    for action in actions.unbind(dim=1):
        vec.step(action)
        pending = ~attempted
        support = (wheels.data.found > 0).reshape(env.num_envs, 4, -1).any(2)
        supported |= pending & support.all(1)
        hit = (body.data.found > 0).flatten(1).any(1)
        hit |= body.data.force_history.norm(dim=-1).flatten(1).amax(1) > 1.
        contacted_body |= pending & hit
        launch = pending & (term.launch_speed > 0.)
        valid |= launch & supported & ~contacted_body & ~term.failed
        speed = torch.where(launch, term.launch_speed, speed)
        momentum = torch.where(launch, roll_momentum(robot), momentum)
        attempted |= launch | term.failed
    return speed, momentum, valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, action='append', default=[])
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--num-envs', type=int, default=32)
    parser.add_argument('--iterations', type=int, default=12)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.num_envs < max(4, len(args.checkpoint) + 2) or args.iterations < 1:
        parser.error('Use at least four environments and one iteration, with room for all checkpoint seeds.')
    env = make_env(args.num_envs, args.device, 1206)
    try:
        vec = RslRlVecEnvWrapper(env, clip_actions=1.)
        generator = torch.Generator(device=env.device).manual_seed(1206)
        steps = round(1.26 / env.step_dt)
        archive = []
        with torch.inference_mode():
            seeds = seed_actions(env, vec, args.checkpoint, steps)
            ids = torch.arange(env.num_envs, device=env.device)
            objectives = ids % 3
            group = ids % len(seeds)
            centers = seeds[group]
            for iteration in range(args.iterations):
                noise = torch.randn((env.num_envs, 13, seeds.shape[-1]), device=env.device, generator=generator)
                actions = (centers + 0.25 * expand(noise, steps)).clamp(-1., 1.)
                actions[:len(seeds)] = seeds
                if archive:
                    actions[-3:] = archive[-1][0]
                speed, momentum, valid = rollout(env, vec, actions)
                # Three scalarizations retain candidates favoring height,
                # spin, and their product under the same motor envelope.
                scores = torch.stack((speed, momentum, speed * momentum))
                winners = scores.masked_fill(~valid, -torch.inf).argmax(1)
                if valid.any():
                    archive.append((actions[winners].clone(), speed[winners].clone(), momentum[winners].clone(), valid[winners].clone()))
                    centers = actions[winners[objectives]]
                    print(f'Iteration {iteration+1}: {int(valid.sum())} feasible, best pairs {list(zip(speed[winners].tolist(), momentum[winners].tolist()))}', flush=True)
            if not archive:
                print('No feasible takeoff found.')
                return
            actions, speed, momentum, valid = map(torch.cat, zip(*archive))
            winners = torch.stack((speed, momentum, speed * momentum)).masked_fill(~valid, -torch.inf).argmax(1)
            candidates = actions[winners]
            for label, candidate in zip(('vertical', 'roll', 'combined'), candidates, strict=True):
                vz, lx, passed = rollout(env, vec, candidate.expand(env.num_envs, -1, -1))
                print(f'REPLAY {label}: {int(passed.sum())}/{env.num_envs}; pairs {list(zip(vz[passed].tolist(), lx[passed].tolist()))}', flush=True)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(args.output, actions=candidates.cpu().numpy(), step_dt=env.step_dt,
                                    search_vz=speed[winners].cpu().numpy(), search_lx=momentum[winners].cpu().numpy())
    finally:
        env.close()


if __name__ == '__main__':
    main()
