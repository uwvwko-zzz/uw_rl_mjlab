"""Record a Dog27-Biped rollout and optimize rear-wheel action residuals in MuJoCo."""

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from src.tasks.velocity.config.dog27.biped.biped_env_cfg import (
    BIPED_LONGITUDINAL_LIMIT,
    WHEEL_LEGS,
    dog27_biped_env_cfg,
    dog27_biped_runner_cfg,
    nose_up_pitch,
    planar_velocity,
)
from src.tasks.velocity.rl import VelocityOnPolicyRunner

KNOT_COUNT = 7
CURVE_PARAMETERS = 2 * (KNOT_COUNT - 2)
PLAN_PARAMETERS = CURVE_PARAMETERS + 3
RESIDUAL_LIMIT = .25


def plan_components(plan):
    interior = plan[..., :CURVE_PARAMETERS].reshape(*plan.shape[:-1], KNOT_COUNT - 2, 2)
    boundary = torch.zeros_like(interior[..., :1, :])
    knots = torch.cat((boundary, interior, boundary), dim=-2)
    feedback = plan[..., CURVE_PARAMETERS:CURVE_PARAMETERS + 2]
    damping = plan[..., -1]
    return knots, feedback, damping


class BipedRollout:
    def __init__(self, args):
        cfg = dog27_biped_env_cfg(play=True)
        cfg.seed = args.seed
        cfg.scene.num_envs = args.samples
        cfg.terminations.clear()
        # Keep the search worlds identical, including actuator and contact parameters.
        for event in ('foot_friction', 'base_com', 'encoder_bias'):
            cfg.events.pop(event, None)
        self.env = ManagerBasedRlEnv(cfg, device=args.device)
        agent = dog27_biped_runner_cfg()
        self.vec = RslRlVecEnvWrapper(self.env, clip_actions=agent.clip_actions)
        try:
            runner = VelocityOnPolicyRunner(self.vec, asdict(agent), device=args.device)
            runner.load(str(args.checkpoint), load_cfg={'actor': True}, map_location=args.device)
            self.policy = runner.get_inference_policy()
        except BaseException:
            self.vec.close()
            raise
        self.posture = self.env.command_manager.get_term('posture')
        self.twist = self.env.command_manager.get_term('twist')
        self.robot = self.env.scene['robot']
        wheel_names = self.env.action_manager.get_term('wheel_vel').target_names
        leg_count = self.env.action_manager.get_term('joint_pos').action_dim
        self.leg_ids = self.env.action_manager.get_term('joint_pos').target_ids
        self.rear_actions = [leg_count + wheel_names.index(f'{side}_foot_joint') for side in ('RR', 'RL')]
        self.command = torch.zeros(3, device=args.device)
        self.twist._update_command = self.update_command
        self.seed = args.seed
        self.speed = args.speed
        self.dt = self.env.step_dt
        self.rise_step = round(1. / self.dt)
        self.move_step = round(5. / self.dt)
        self.stop_step = self.move_step + round(args.duration / self.dt)
        self.end_step = self.stop_step + round(2. / self.dt)

    def update_command(self, *_args, **_kwargs):
        self.twist.vel_command_b.copy_(self.command)

    def sample(self, obs, action, policy_action, offset, count):
        r = self.robot.data
        values = {
            'actor_obs': obs['actor'],
            'qpos': self.env.sim.data.qpos,
            'qvel': self.env.sim.data.qvel,
            'root_pos_w': r.root_link_pos_w,
            'root_quat_w': r.root_link_quat_w,
            'root_lin_vel_w': r.root_link_lin_vel_w,
            'root_ang_vel_w': r.root_link_ang_vel_w,
            'joint_pos': r.joint_pos,
            'joint_vel': r.joint_vel,
            'wheel_contact': self.posture.wheel_contacts,
            'twist_command': self.twist.command,
            'posture_command': self.posture.command,
            'policy_action': policy_action,
            'action': action,
            'rear_wheel_residual': offset,
        }
        return {name: value[:count].clone() for name, value in values.items()}

    @torch.inference_mode()
    def run(self, plan, *, record_count=0):
        self.command.zero_()
        self.posture.set_mode(0)
        obs, _ = self.env.reset(seed=self.seed)
        r = self.robot.data
        traces = []
        frames = []
        knots, feedback, damping = plan_components(plan)
        # Linear knots with fixed zero endpoints avoid discontinuities at the segment boundaries.
        ticks = torch.linspace(0., KNOT_COUNT - 1, self.stop_step - self.move_step, device=knots.device)
        lo = ticks.long().clamp_max(KNOT_COUNT - 2)
        curve = torch.lerp(knots[:, lo], knots[:, lo + 1], (ticks - lo)[None, :, None])
        taper = (torch.minimum(ticks, KNOT_COUNT - 1 - ticks) * 2.).clamp(0., 1.)
        offsets = torch.zeros_like(knots[:, 0])
        previous_drive = torch.zeros_like(damping)
        for step in range(self.end_step):
            if step == self.rise_step:
                self.posture.set_mode(1)
            if step == self.move_step:
                self.command[0] = self.speed
            if step == self.stop_step:
                self.command.zero_()
            nominal = self.policy(obs)
            action = nominal.clamp(-1., 1.)
            current_drive = .5 * (action[:, self.rear_actions[0]] - action[:, self.rear_actions[1]])
            if self.move_step <= step < self.stop_step:
                ready = (self.posture.command[:, 1] >= .99) & (self.twist.command[:, 0] > 0.)
                frame = step - self.move_step
                v = planar_velocity(r)
                error = torch.stack(((self.speed - v[:, 0]) / .30, -r.root_link_ang_vel_w[:, 2] / .4), dim=1)
                correction = error * feedback
                correction[:, 0] += damping * (previous_drive - current_drive)
                offset = (curve[:, frame] + taper[frame] * correction).clamp(-RESIDUAL_LIMIT, RESIDUAL_LIMIT)
                offset *= ready[:, None]
                drive, differential = offset.unbind(1)
                action[:, self.rear_actions] += torch.stack((drive + differential, -drive + differential), dim=1)
            else:
                offset = offsets
            action.clamp_(-1., 1.)
            previous_drive = .5 * (action[:, self.rear_actions[0]] - action[:, self.rear_actions[1]])
            if record_count:
                frames.append(self.sample(obs, action, nominal, offset, record_count))
            obs, *_ = self.vec.step(action)
            if record_count:
                frames[-1]['joint_effort'] = r.qfrc_actuator[:record_count].clone()
            if step >= self.move_step:
                heading_speed = planar_velocity(r)
                traces.append(torch.stack((
                    heading_speed[:, 0], heading_speed[:, 1], r.root_link_ang_vel_w[:, 2],
                    self.env._dog27_biped_rewards['biped_balanced'], nose_up_pitch(r.projected_gravity_b),
                    r.root_link_pos_w[:, 2] - self.env.scene.env_origins[:, 2],
                    r.root_link_ang_vel_w[:, :2].norm(dim=1),
                    r.joint_vel[:, self.leg_ids].square().mean(1),
                ), dim=1))
        states = torch.stack(traces)
        moving = states[:self.stop_step - self.move_step]
        window_size = round(.20 / self.dt)
        usable = moving[window_size:len(moving) // window_size * window_size]
        speed = usable[:, :, 0].reshape(-1, window_size, self.env.num_envs).mean(1)
        balanced = moving[:, :, 3].mean(0)
        finite = states.isfinite().all(dim=(0, 2))
        upright = ((states[:, :, 4] > .85) & (states[:, :, 4] < 1.76) & (states[:, :, 5] > .55)).all(0)
        stopped_speed = states[-window_size * 5:, :, 0].abs().mean(0)
        slow_fraction = (speed < .35 * self.speed).float().mean(0)
        tracking_mae = (speed - self.speed).abs().mean(0)
        speed_change = speed.diff(dim=0).square().mean(0).sqrt()
        tilt_rate = moving[:, :, 6].square().mean(0).sqrt()
        leg_speed = moving[:, :, 7].mean(0).sqrt()
        cost = (
            1.5 * ((speed - self.speed) / self.speed).square().mean(0)
            + .85 * (speed.diff(dim=0) / self.speed).square().mean(0)
            + 1.5 * slow_fraction
            + .35 * (moving[:, :, 2] / .4).square().mean(0)
            + .25 * (moving[:, :, 1] / self.speed).square().mean(0)
            + 1.25 * (1. - balanced)
            + .35 * (tilt_rate / .35).square()
            + .20 * (leg_speed / 1.2).square()
            + .20 * (stopped_speed / self.speed).square()
        )
        metrics = {
            'cost': cost,
            'mean_forward_m_s': speed.mean(0),
            'speed_std_m_s': speed.std(0, unbiased=False),
            'slow_fraction': slow_fraction,
            'tracking_mae_m_s': tracking_mae,
            'speed_change_rms_m_s': speed_change,
            'tilt_rate_rms_rad_s': tilt_rate,
            'leg_speed_rms_rad_s': leg_speed,
            'mean_abs_yaw_rad_s': moving[:, :, 2].abs().mean(0),
            'balanced_fraction': balanced,
            'stopped_abs_vx_m_s': stopped_speed,
            'valid': finite & upright,
        }
        history = None
        if record_count:
            history = {name: torch.stack([f[name] for f in frames]).cpu().numpy() for name in frames[0]}
        return metrics, history


@torch.inference_mode()
def search(rollout, args):
    rng = torch.Generator(device=args.device).manual_seed(args.seed + 1)
    plans = torch.zeros((args.samples, PLAN_PARAMETERS), device=args.device)
    best = plans[0].clone()
    center = best.clone()
    spread = torch.full_like(center, .10)
    spread[-1] = .25
    best_cost = float('inf')
    proposals = []
    for iteration in range(args.iters):
        noise = torch.randn(plans.shape, generator=rng, device=args.device)
        plans[:] = center + noise * spread
        plans[:, :-1].clamp_(-RESIDUAL_LIMIT, RESIDUAL_LIMIT)
        plans[:, -1].clamp_(0., .85)
        plans[0] = 0.
        plans[1] = best
        metrics, _ = rollout.run(plans)
        baseline_cost = metrics['cost'][0].item()
        score = torch.where(metrics['valid'], metrics['cost'], torch.inf)
        elite = score.argsort()[:max(4, args.samples // 6)]
        winner = elite[0]
        if score[winner].item() < best_cost:
            best_cost = score[winner].item()
            best = plans[winner].clone()
        elite = elite[score[elite].isfinite()]
        if not len(elite):
            break
        proposals.extend((score[i].item(), plans[i].clone()) for i in elite[:2])
        good = plans[elite]
        center = good.mean(0)
        spread = good.std(0, unbiased=False).clamp(.025, .12)
        spread[-1] = spread[-1].clamp_min(.08)
        print(f'[search {iteration + 1}/{args.iters}] baseline={baseline_cost:.4f} best={best_cost:.4f}', flush=True)
    group_size = 4
    finalists = []
    for _, candidate in sorted(proposals, key=lambda item: item[0]):
        if candidate.abs().max() > 0. and all(not torch.equal(candidate, p) for p in finalists):
            finalists.append(candidate)
        if len(finalists) == min(5, args.samples // group_size - 1):
            break
    selected = torch.zeros_like(best)
    if finalists:
        plans.zero_()
        for index, candidate in enumerate(finalists, 1):
            plans[index * group_size:(index + 1) * group_size] = candidate
        metrics, _ = rollout.run(plans)
        nominal = slice(0, group_size)
        alternatives = [
            (metrics['cost'][i:i + group_size].mean().item(), candidate)
            for i, candidate in zip(range(group_size, len(finalists) * group_size + 1, group_size), finalists)
            if improved(metrics, nominal, slice(i, i + group_size))
        ]
        if alternatives:
            selected = min(alternatives, key=lambda item: item[0])[1]
        else:
            selected = finalists[0]
    plans.zero_()
    plans[1::2] = selected
    metrics, history = rollout.run(plans, record_count=8)
    nominal = slice(0, None, 2)
    candidate = slice(1, None, 2)
    accepted = bool(selected.abs().max() > 0. and improved(metrics, nominal, candidate))
    if not accepted and args.iters:
        print('[validation] Candidate did not pass repeated playback.', flush=True)
    summary = {name: np.stack([value[nominal].cpu().numpy(), value[candidate].cpu().numpy()])
               for name, value in metrics.items()}
    representative = [
        group + 2 * int((metrics['cost'][group:8:2] - metrics['cost'][group::2].median()).abs().argmin())
        for group in (0, 1)
    ]
    recorded = {name: value[:, representative] for name, value in history.items()}
    return selected, summary, recorded, accepted, representative


def improved(metrics, nominal, candidate):
    return bool(
        metrics['valid'][candidate].all()
        and metrics['cost'][candidate].mean() < metrics['cost'][nominal].mean()
        and metrics['tracking_mae_m_s'][candidate].mean() < metrics['tracking_mae_m_s'][nominal].mean()
        and metrics['speed_change_rms_m_s'][candidate].mean() < metrics['speed_change_rms_m_s'][nominal].mean()
        and metrics['tilt_rate_rms_rad_s'][candidate].mean() < metrics['tilt_rate_rms_rad_s'][nominal].mean()
        and metrics['slow_fraction'][candidate].mean() <= metrics['slow_fraction'][nominal].mean()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Output .npz file')
    parser.add_argument('--speed', type=float, default=.40)
    parser.add_argument('--duration', type=float, default=4.)
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--iters', type=int, default=4, help='Set to 0 to record without optimizing')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'checkpoint not found: {args.checkpoint}')
    if not 0. < args.speed <= BIPED_LONGITUDINAL_LIMIT or not math.isfinite(args.duration) or args.duration < 1.:
        parser.error(f'speed must be in (0, {BIPED_LONGITUDINAL_LIMIT:g}] and duration at least 1 second')
    if args.samples < 8 or args.iters < 0 or args.seed < 0 or args.output.suffix != '.npz':
        parser.error('require at least 8 samples, nonnegative iterations and seed, and an .npz output')

    rollout = BipedRollout(args)
    try:
        plan, metrics, frames, accepted, representative = search(rollout, args)
        knots, feedback, damping = plan_components(plan)
        label = 'optimized' if accepted else ('unverified_candidate' if plan.any() else 'baseline_repeat')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output, **frames,
            labels=['baseline', label],
            optimized_accepted=accepted,
            time_s=np.arange(rollout.end_step) * rollout.dt,
            control_dt_s=rollout.dt,
            command_segment_s=np.array([rollout.move_step, rollout.stop_step]) * rollout.dt,
            joint_names=rollout.robot.joint_names,
            wheel_contact_names=WHEEL_LEGS,
            rear_residual_names=['drive', 'differential'],
            rear_residual_knots=knots.cpu().numpy(),
            rear_residual_feedback=feedback.cpu().numpy(),
            rear_residual_damping=damping.item(),
            checkpoint=str(args.checkpoint),
            world_origins=rollout.env.scene.env_origins[representative].cpu().numpy(),
            rear_residual_time_s=np.linspace(rollout.move_step, rollout.stop_step - 1, KNOT_COUNT) * rollout.dt,
            **metrics,
        )
        for key, value in metrics.items():
            print(key, value.mean(1).tolist())
        print(args.output)
    finally:
        rollout.vec.close()


if __name__ == '__main__':
    main()
