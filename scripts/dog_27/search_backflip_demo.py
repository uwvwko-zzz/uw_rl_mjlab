"""Search for a physically replayable Dog27 backflip demonstration."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp
from mjlab.rl import RslRlVecEnvWrapper

from src.assets.robots.dog27.dog27_constants import get_spec
from src.tasks.velocity.config.dog27.backflip_env_cfg import (
    dog27_backflip_env_cfg, dog27_backflip_runner_cfg, flip_state, reset_flip,
)
from src.tasks.velocity.rl import VelocityOnPolicyRunner

DT = .02
STEPS = 180
SEED = 42
# Control-step indices relative to the instruction at 0.85 s.
KNOTS = (0, 8, 13, 17, 21, 25, 30, 38, 52, 75)
MOTOR_GROUP = (0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5)
MIRROR = (1., 1., 1., -1., -1., -1., 1., 1., 1., -1., -1., -1.)


def reset_demo(env, env_ids, *, play, pitch14):
    reset_flip(env, env_ids, play=play, pitch14=pitch14)
    mdp.reset_root_state_uniform(env, env_ids, pose_range={})


def make_env(n, device, legacy=False):
    cfg = dog27_backflip_env_cfg(play=True, pitch14=True)
    cfg.seed = SEED
    cfg.scene.num_envs = n
    cfg.terminations.clear()
    cfg.rewards.clear()
    if legacy:
        cfg.scene.entities['robot'].spec_fn = get_spec
    else:
        cfg.events['reset_base'].func = reset_demo
    return ManagerBasedRlEnv(cfg, device=device)


def rollout(env, actions=None, policy=None, legacy=False, record=False, rear_first=False,
            record_index=0):
    obs, _ = env.reset(seed=None if legacy else SEED)
    robot = env.scene['robot'].data
    wheels = env.scene['wheel_ground_contact']
    body = env.scene['flip_nonwheel_contact']
    n, device = env.num_envs, env.device
    height0 = robot.root_link_pos_w[:, 2].clone()
    mass = robot.model.body_mass[:, robot.indexing.body_ids]
    mass_total = mass.sum(1)
    phase = torch.zeros(n, device=device, dtype=torch.long)
    angle = torch.zeros(n, device=device)
    air_steps = torch.zeros(n, device=device)
    launch_v = torch.zeros(n, device=device)
    launch_spin = torch.zeros(n, device=device)
    landing_up = torch.zeros(n, device=device)
    pose_error = torch.zeros(n, device=device)
    stable_steps = torch.zeros(n, device=device)
    max_height = torch.zeros(n, device=device)
    rear_support = torch.zeros(n, device=device)
    rear_streak = torch.zeros(n, device=device)
    rear_at_launch = torch.zeros(n, device=device)
    peak_rear_streak = torch.zeros(n, device=device)
    lost_rear_first = torch.zeros(n, device=device, dtype=torch.bool)
    wheel_first = torch.zeros(n, device=device, dtype=torch.bool)
    samples = []
    command = flip_state(env).start
    action_term = env.action_manager.get_term('joint_pos')
    if legacy:
        process = action_term.process_actions

        def legacy_process(action):
            age = env.episode_length_buf * DT - command
            process(torch.where((age < 0.)[:, None], 0., action))

        action_term.process_actions = legacy_process
    front = [wheels.primary_names.index(k) for k in ('FR_foot','FL_foot')]
    rear = [wheels.primary_names.index(k) for k in ('RR_foot','RL_foot')]

    for step in range(STEPS):
        age = env.episode_length_buf * DT - command
        action = policy(obs) if policy is not None else actions[:, step]
        action = action.clamp(-1., 1.)
        applied = torch.where((age < 0.)[:, None], 0., action) if legacy else action
        obs, _, _, _, _ = env.step(action if legacy else applied)

        contacts = (wheels.data.found > 0).reshape(n, 4, -1).any(2)
        body_contact = (body.data.found > 0).flatten(1).any(1)
        grounded = contacts.any(1)
        vz = (mass * robot.body_com_lin_vel_w[..., 2]).sum(1) / mass_total
        spin = -robot.root_link_ang_vel_b[:, 1]
        upright = -robot.projected_gravity_b[:, 2]
        rise = robot.root_link_pos_w[:, 2] - height0
        max_height = torch.maximum(max_height, rise)
        pushing = (age >= .2) & (phase == 0) & ~contacts[:, front].any(1) & contacts[:, rear].any(1)
        rear_support += pushing * DT
        takeoff = (age >= .20) & (age < 1.0) & (phase == 0) & ~grounded & ~body_contact & (vz > .15)
        unsupported_rear = (age >= 0.) & (phase == 0) & ~contacts[:, rear].any(1) & ~takeoff
        lost_rear_first |= unsupported_rear
        rear_at_launch = torch.where(takeoff, rear_streak, rear_at_launch)
        rear_load = wheels.data.force.reshape(n, 4, -1, 3)[:, rear, :, 2].sum((1, 2)).abs()
        rear_streak = torch.where(pushing & ~body_contact & (rear_load > .25 * mass_total * 9.81),
                                  rear_streak + DT, 0.)
        peak_rear_streak = torch.maximum(peak_rear_streak, rear_streak)
        launch_v = torch.where(takeoff, vz, launch_v)
        launch_spin = torch.where(takeoff, spin, launch_spin)
        phase[takeoff] = 1
        flight = phase == 1
        touching = flight & (grounded | body_contact)
        wheel_first |= touching & grounded & ~body_contact
        landing_up = torch.where(touching, upright, landing_up)
        clean_air = flight & ~touching
        angle += clean_air * spin.clamp(-30., 30.) * DT
        air_steps += clean_air
        phase[touching] = 2
        error = (robot.joint_pos - robot.default_joint_pos).abs().mean(1)
        standing = (phase == 2) & (upright > .92) & contacts.all(1) & ~body_contact & (
            robot.root_link_lin_vel_w.norm(dim=1) < .30
        ) & (robot.root_link_ang_vel_b.norm(dim=1) < .8) & (error < .25)
        stable_steps = torch.where(standing, stable_steps + 1., 0.)
        pose_error = error
        if record:
            j = record_index
            samples.append({
                'qpos': env.sim.data.qpos[j].clone(),
                'qvel': env.sim.data.qvel[j].clone(),
                'actions': applied[j].clone(),
                'joint_targets': robot.joint_pos_target[j, action_term.target_ids].clone(),
                'contacts': contacts[j].clone(),
                'wheel_forces': wheels.data.force[j].reshape(4, -1, 3).sum(1).clone(),
                'body_contact': body_contact[j].clone(),
                'angle': angle[j].clone(),
                'vz': vz[j].clone(),
            })
    complete = (angle >= 5.5) & (angle < 7.1) & wheel_first & (landing_up > .70) & (stable_steps >= 15)
    correct_order = (rear_at_launch >= 2 * DT - 1e-6) & ~lost_rear_first
    if rear_first:
        complete &= correct_order
    # Give near-complete flight credit, then favor upright, stable touchdown.
    score = (angle.clamp(-1., 6.4) + .38 * launch_v.clamp(0., 3.)
             + .085 * launch_spin.clamp(-5., 24.)
             + .25 * max_height.clamp(0., .8) + .65 * rear_support.clamp_max(.2)
             + .45 * (angle > 4.2) * wheel_first * (1. + landing_up)
             + 8. * complete)
    if rear_first:
        # Valid takeoffs outrank every wrong-order candidate. Before any is
        # found, prioritize learning the immediately preceding support phase.
        shaping = (10. * peak_rear_streak.clamp_max(.12) + 20. * rear_at_launch.clamp_max(.12)
                   - 2. * lost_rear_first)
        score = torch.where(correct_order, 30. + score, shaping + .10 * score)
    metrics = torch.stack((score, angle.rad2deg(), air_steps * DT, launch_v,
                           launch_spin, landing_up, wheel_first.float(),
                           stable_steps * DT, complete.float(), rear_support,
                           max_height, pose_error, rear_at_launch, correct_order.float()), dim=-1)
    trajectory = {
        key: torch.stack([row[key] for row in samples]).cpu().numpy() for key in samples[0]
    } if record else None
    return metrics, trajectory


def expand(parameters, baseline):
    frames = torch.arange(STEPS, device=baseline.device) * DT
    knots = baseline.new_tensor(KNOTS) * DT + .85
    index = torch.searchsorted(knots, frames).sub(1).clamp(0, len(KNOTS)-2)
    frac = ((frames - knots[index]) / (knots[index+1] - knots[index])).clamp(0., 1.)
    frac = (frac * frac * (3. - 2. * frac))[None, :, None]
    offsets = parameters[:, index].lerp(parameters[:, index+1], frac)
    offsets *= ((frames >= knots[0]) & (frames < knots[-1]))[None, :, None]
    group = torch.as_tensor(MOTOR_GROUP, device=baseline.device)
    mirror = baseline.new_tensor(MIRROR)
    return (baseline[None] + offsets[:, :, group] * mirror).clamp(-1., 1.)


def save(path, env, metrics, data):
    names = env.action_manager.get_term('joint_pos').target_names
    wheels = env.scene['wheel_ground_contact'].primary_names
    np.savez_compressed(path, **data, dt=DT, action_joint_names=names,
                        wheel_contact_names=wheels, launch_and_landing=metrics[0].cpu().numpy(),
                        metric_names=('score','angle_deg','air_s','launch_vz','launch_spin',
                                      'landing_upright','wheel_first','stable_s','complete',
                                      'rear_support_s','rise','final_pose_error',
                                      'loaded_rear_only_before_launch_s','front_first'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--rounds', type=int, default=20)
    parser.add_argument('--initial-actions', type=Path)
    parser.add_argument('--rear-first', action='store_true',
                        help='Require a loaded rear-only phase immediately before takeoff.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        old = make_env(1, args.device, legacy=True)
        agent = dog27_backflip_runner_cfg()
        vec = RslRlVecEnvWrapper(old, clip_actions=agent.clip_actions)
        try:
            runner = VelocityOnPolicyRunner(vec, asdict(agent), device=args.device)
            runner.load(str(args.checkpoint), load_cfg={'actor':True}, map_location=args.device)
            metrics, data = rollout(old, policy=runner.get_inference_policy(), legacy=True, record=True)
            save(args.output / 'historical_baseline.npz', old, metrics, data)
            print('HISTORICAL', metrics[0].tolist(), flush=True)
            base = torch.as_tensor(data['actions'], device=args.device)
        finally:
            vec.close()

        search_base = base if args.initial_actions is None else torch.as_tensor(
            np.load(args.initial_actions), device=args.device,
        )
        env = make_env(args.batch, args.device)
        try:
            mean = base.new_zeros((len(KNOTS), 6))
            sigma = torch.ones_like(mean) * .28
            if args.rear_first and args.initial_actions is None:
                mean[1:5, 1] = -.35   # Fold the front thigh.
                mean[1:5, 2] = .45    # Fold the front calf.
                mean[1:5, 4] = -.30   # Keep the rear leg extended under load.
                mean[1:5, 5] = .40
                sigma[1:6] = .45
            best_score = -float('inf')
            best_actions = search_base.clone()
            generator = torch.Generator(device=args.device).manual_seed(428)
            for i in range(args.rounds):
                samples = mean + sigma * torch.randn(
                    (args.batch, *mean.shape), device=args.device, generator=generator,
                )
                samples[1] = 0.
                samples[:, -1] = 0.
                candidates = expand(samples, search_base)
                # A second seed advances the front trajectory and delays the
                # rear trajectory around the push, with a smooth return.
                count = args.batch // 4
                if i < 3 and count > 2:
                    frames = torch.arange(STEPS, device=base.device)
                    blend = ((frames - 48.) / 6.).clamp(0., 1.) * ((73. - frames) / 7.).clamp(0., 1.)
                    blend = blend[None, :, None]
                    group = candidates[2:count]
                    shifted = torch.cat((
                        group[:, (frames + 3).clamp_max(STEPS-1), :6],
                        group[:, (frames - 3).clamp_min(0), 6:],
                    ), dim=2)
                    group.lerp_(shifted, blend)
                candidates[0] = best_actions
                metrics, _ = rollout(env, actions=candidates, rear_first=args.rear_first)
                ranks = metrics[:, 0].topk(max(8, args.batch//12)).indices
                winner = ranks[0]
                if i == 0:
                    print('SEARCH SEED', metrics[1].tolist(), flush=True)
                if metrics[winner, 0].item() > best_score:
                    best_score = metrics[winner, 0].item()
                    best_actions = candidates[winner].clone()
                    np.save(args.output / 'best_actions.npy', best_actions.cpu().numpy())
                elite = samples[ranks]
                mean = .25 * mean + .75 * elite.mean(0)
                sigma = (.35 * sigma + .65 * elite.std(0)).clamp(.055, .45)
                print('ROUND', i+1, 'best', metrics[winner].tolist(),
                      'front_first', int(metrics[:, 13].sum()),
                      'successes', int(metrics[:, 8].sum()), flush=True)
                if metrics[winner, 8] and i >= 3:
                    break
        finally:
            env.close()

        replay = make_env(1, args.device)
        try:
            for name, action in (
                ('current_baseline', base), ('best_candidate', best_actions),
            ):
                metrics, data = rollout(replay, actions=action[None], record=True, rear_first=args.rear_first)
                valid = not args.rear_first or bool(metrics[0, 13])
                label = f'{name}_wrong_order' if name == 'best_candidate' and not valid else name
                save(args.output / f'{label}.npz', replay, metrics, data)
                print('REPLAY', name, metrics[0].tolist(), flush=True)
        finally:
            replay.close()


if __name__ == '__main__':
    main()
