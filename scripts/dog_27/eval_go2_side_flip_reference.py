"""Map the public Go2 right side-flip and measure Dog27 reference tracking."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.managers import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper

from scripts.dog_27.prepare_backflip_reference import SOURCE_ORDER
from scripts.dog_27.search_side_flip import make_env, prepare
from src.assets.robots.dog27.pose import DEFAULT_ANGLES
from src.tasks.velocity.config.dog27.backflip_mimic_env_cfg import (
    DOG27_LEG_JOINT_NAMES,
    go2_joint_signs,
)
from src.tasks.velocity.config.dog27.side_flip_env_cfg import collision_clearance


def load_reference(path):
    clip = json.loads(path.read_text())
    frames = np.asarray(clip['Frames'], dtype=np.float32)
    dt = float(clip['FrameDuration'])
    if frames.ndim != 2 or frames.shape[1] != 49 or len(frames) < 2 or not np.isfinite(frames).all() or dt <= 0.:
        raise ValueError('Expected a finite Go2 AMP trajectory with 49 columns and positive frame duration.')
    x, y, z, w = frames[:, 3:7].T
    roll = np.unwrap(np.arctan2(2. * (w*x + y*z), 1. - 2. * (x*x + y*y)))
    roll -= roll[0]
    order = [SOURCE_ORDER.index(name) for name in DOG27_LEG_JOINT_NAMES]
    joints = frames[:, np.array(order) + 7] * np.asarray(go2_joint_signs())
    targets = np.asarray(DEFAULT_ANGLES) + joints - joints[0]
    return frames, dt, roll, targets


def reference_geometry(env, body, action_names, frames, targets):
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    root = int(np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0])
    start = int(model.jnt_qposadr[root])
    qpos_ids = [model.joint(f'robot/{name}').qposadr.item() for name in action_names]
    robot = env.scene['robot'].data
    geoms = robot.indexing.geom_ids[body.geom_ids].cpu().numpy()
    bounds = model.geom_aabb[geoms].reshape(-1, 2, 3)
    standing_height = float(robot.root_link_pos_w[0, 2] - env.scene.env_origins[0, 2])
    result = []
    for frame, target in zip(frames, targets, strict=True):
        data.qpos[start + 2] = standing_height + frame[2] - frames[0, 2]
        data.qpos[start + 3:start + 7] = frame[[6, 3, 4, 5]]
        data.qpos[qpos_ids] = target
        mujoco.mj_forward(model, data)
        axes = data.geom_xmat[geoms].reshape(-1, 3, 3)[:, 2]
        bottom = data.geom_xpos[geoms, 2] + (axes * bounds[:, 0]).sum(1) - (np.abs(axes) * bounds[:, 1]).sum(1)
        result.append((data.qpos[start + 2], bottom.min()))
    return np.asarray(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-envs', type=int, default=16)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    frames, dt, ref_roll, targets = load_reference(args.source)
    env = make_env(args.num_envs, args.device, 1206)
    try:
        vec = RslRlVecEnvWrapper(env, clip_actions=1.)
        joint_action = env.action_manager.get_term('joint_pos')
        action_names = joint_action.target_names
        targets = targets[:, [DOG27_LEG_JOINT_NAMES.index(name) for name in action_names]]
        joints = env.scene['robot'].data.soft_joint_pos_limits[:, joint_action.target_ids]
        body = SceneEntityCfg('robot', geom_names=(r'(base_link|.*_(hip|thigh|calf))(_[0-9]+)?_collision',))
        body.resolve(env.scene)
        with torch.inference_mode():
            _, term = prepare(env, vec)
            kinematic = reference_geometry(env, body, action_names, frames, targets)
            times = np.arange(len(frames)) * dt
            target_times = np.arange(round(times[-1] / env.step_dt) + 1) * env.step_dt
            targets = np.stack([np.interp(target_times, times, q) for q in targets.T], axis=1)
            requested = torch.as_tensor(targets, device=env.device, dtype=torch.float32)
            default = env.scene['robot'].data.default_joint_pos[:, joint_action.target_ids]
            hit = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
            touchdown = torch.full((env.num_envs, 4), float('nan'), device=env.device)
            crossings = torch.full((env.num_envs, 2, 3), float('nan'), device=env.device)
            saturated = torch.zeros(requested.shape[1], device=env.device, dtype=torch.long)
            for index, target in enumerate(requested):
                clipped = target.clamp(joints[..., 0], joints[..., 1])
                saturated += (clipped != target).sum(0)
                action = (clipped - default) / joint_action.cfg.scale
                vec.step(action.clamp(-1., 1.))
                robot = env.scene['robot'].data
                height = robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
                clearance = collision_clearance(env, body)
                first = term._terms['touchdown'] & ~hit
                row = torch.stack((torch.rad2deg(term.landing_turn), term.flight_time, height,
                                   term._terms['standing_wheel_first']), dim=1)
                touchdown[first] = row[first]
                for j, angle in enumerate((180, 270)):
                    reached = ~hit & (torch.rad2deg(term.rotation) >= angle) & crossings[:, j, 0].isnan()
                    crossing = torch.stack((height, clearance, torch.full_like(height, index * env.step_dt)), dim=1)
                    crossings[:, j][reached] = crossing[reached]
                hit |= first
            print(f'Tracking soft-limit clips: {int(saturated.sum())} of {requested.numel() * env.num_envs} joint targets')
            print(f'Per-joint clips: {dict(zip(action_names, saturated.tolist(), strict=True))}')
            print(f'Dog27 launched {int((term.launch_speed > 0.).sum())}/{env.num_envs}, first contact {int(hit.sum())}, '
                  f'wheel first {int((touchdown[:, 3] == 1).sum())}, settled {int((term.completed & ~term.failed).sum())}')
            if hit.any():
                print(f'Dog27 mean first contact: {touchdown[hit].mean(0).tolist()} '
                      '(degrees, flight seconds, root height m, wheel-first fraction)')
            for j, angle in enumerate((180, 270)):
                i = np.abs(np.rad2deg(ref_roll) - angle).argmin()
                reached = crossings[:, j, 0].isfinite()
                values = crossings[reached, j, :2].mean(0).tolist() if reached.any() else None
                print(f'{angle} degrees: Go2 root height {frames[i, 2]:.3f} m; '
                      f'Dog27 kinematic root and clearance {kinematic[i].round(3).tolist()}; '
                      f'Dog27 dynamics reached {int(reached.sum())}/{env.num_envs}, mean heights {values}')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.output, step_dt=env.step_dt, dog27_joint_targets=targets, joint_names=action_names,
                go2_roll_rad=ref_roll, go2_root_height=frames[:, 2], go2_step_dt=dt,
                dog27_kinematic_heights=kinematic,
                touchdown=touchdown.cpu().numpy(), crossings=crossings.cpu().numpy(),
                launch_speed=term.launch_speed.cpu().numpy(), launch_spin=term.launch_spin.cpu().numpy(),
                soft_limit_clips=saturated.cpu().numpy(),
            )
    finally:
        env.close()


if __name__ == '__main__':
    main()
