"""Convert the public 50 Hz Go2 backflip into a Dog27 Go2W-style reference."""

import argparse
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from src.tasks.velocity.config.dog27.backflip_mimic_env_cfg import (
    DOG27_LEG_JOINT_NAMES, MOTION_DIR, REFERENCE_FILE, go2_joint_signs,
    go2w_backflip_robot_spec, go2w_backflip_standing_height, wheel_bottom_heights,
)

SOURCE_ORDER = tuple(f'{leg}_{joint}_joint' for leg in ('FL', 'FR', 'RL', 'RR')
                     for joint in ('hip', 'thigh', 'calf'))


def make_model():
    spec = go2w_backflip_robot_spec()
    spec.worldbody.add_geom(
        name='ground', type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, .05),
        contype=0, conaffinity=1, rgba=(.24, .28, .32, 1.),
    )
    model = spec.compile()
    return model


def convert(source, output):
    clip = json.loads(source.read_text())
    source_frames = np.asarray(clip['Frames'], dtype=np.float64)
    dt = float(clip['FrameDuration'])
    if source_frames.ndim != 2 or source_frames.shape[1] != 49 or not np.isclose(dt, .02):
        raise ValueError('Expected the Go2 agile dataset in its 49-column 50 Hz format')

    model = make_model()
    data = mujoco.MjData(model)
    joint_ids = [model.joint(name).id for name in DOG27_LEG_JOINT_NAMES]
    qpos_ids = model.jnt_qposadr[joint_ids]
    qvel_ids = model.jnt_dofadr[joint_ids]
    limits = model.jnt_range[joint_ids]
    reorder = [SOURCE_ORDER.index(name) for name in DOG27_LEG_JOINT_NAMES]
    mapped = source_frames[:, np.asarray(reorder) + 7] * np.asarray(go2_joint_signs())
    joint_pos = np.clip(mapped, limits[:, 0], limits[:, 1])
    root_quat = source_frames[:, [6, 3, 4, 5]].copy()
    root_quat /= np.linalg.norm(root_quat, axis=1, keepdims=True)
    for i in range(1, len(root_quat)):
        if np.dot(root_quat[i-1], root_quat[i]) < 0:
            root_quat[i] *= -1
    root_pos = source_frames[:, :3].copy()
    root_pos -= root_pos[0].copy()
    root_pos[:, 2] += go2w_backflip_standing_height()
    feet_ids = [model.body(f'{leg}_foot').id for leg in ('FL', 'FR', 'RL', 'RR')]
    frames = np.repeat(model.qpos0[None, :], len(root_pos), axis=0)
    feet_b = np.empty((len(frames), 4, 3))
    height_correction = np.zeros(len(frames))
    nonwheel_collision = np.zeros(len(frames), dtype=bool)
    ground = model.geom('ground').id
    for i, row in enumerate(frames):
        row[:3] = root_pos[i]
        row[3:7] = root_quat[i]
        row[qpos_ids] = joint_pos[i]
        data.qpos[:] = row
        mujoco.mj_forward(model, data)
        # Leave at most the same 1 mm nominal compression as the spawn.
        correction = max(0., -.001 - min(wheel_bottom_heights(model, data)))
        root_pos[i, 2] += correction
        height_correction[i] = correction
        row[2] += correction
        data.qpos[:] = row
        mujoco.mj_forward(model, data)
        base_rot = data.xmat[model.body('base_link').id].reshape(3, 3)
        feet_b[i] = (data.xpos[feet_ids] - row[:3]) @ base_rot
        for contact in data.contact[:data.ncon]:
            if ground in (contact.geom1, contact.geom2):
                other = contact.geom2 if contact.geom1 == ground else contact.geom1
                nonwheel_collision[i] |= (
                    contact.dist < -.001 and not model.geom(other).name.endswith('_wheel_collision')
                )

    qvel = np.zeros((len(frames), model.nv))
    for i in range(len(frames)):
        a, b = max(0, i - 1), min(len(frames) - 1, i + 1)
        mujoco.mj_differentiatePos(model, qvel[i], (b-a)*dt, frames[a], frames[b])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, dt=dt, joint_names=DOG27_LEG_JOINT_NAMES, root_pos=root_pos,
        root_quat=root_quat, root_lin_vel=qvel[:, :3], root_ang_vel=qvel[:, 3:6],
        joint_pos=joint_pos, joint_vel=qvel[:, qvel_ids], feet_b=feet_b, qpos=frames,
        wheel_height_correction=height_correction, nonwheel_penetration=nonwheel_collision,
    )
    print(f'{len(frames)} frames at {1/dt:g} Hz; joint-limit corrections: {np.count_nonzero(abs(mapped-joint_pos)>1e-6)}',
          f'max floor correction: {height_correction.max():.3f} m;',
          f'nonwheel penetration frames: {nonwheel_collision.sum()};',
          f'peak leg speed: {abs(qvel[:,qvel_ids]).max():.2f} rad/s', flush=True)
    return model, frames, dt


def record(model, frames, dt, output):
    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 540
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 90., -12., 2.6
    camera.lookat[:] = [float((frames[0, 0]+frames[-1, 0])*.5), 0., .5]
    output.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen([
        'ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', '960x540', '-r', str(round(1/dt)), '-i', '-', '-an', '-c:v',
        'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output),
    ], stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        with mujoco.Renderer(model, width=960, height=540) as renderer:
            for frame in frames:
                data.qpos[:] = frame
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera)
                process.stdin.write(renderer.render().tobytes())
    finally:
        process.stdin.close()
        if process.wait():
            raise RuntimeError('Failed to encode reference preview')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=MOTION_DIR / 'go2_quad_backflip_50hz.txt')
    parser.add_argument('--output', type=Path, default=REFERENCE_FILE)
    parser.add_argument('--video', type=Path)
    args = parser.parse_args()
    model, frames, dt = convert(args.source, args.output)
    if args.video is not None:
        record(model, frames, dt, args.video)


if __name__ == '__main__':
    main()
