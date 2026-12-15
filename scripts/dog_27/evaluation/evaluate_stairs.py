"""Lightweight, single-robot ONNX playback on a full staircase (no training)."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import hashlib
import json

import mujoco
import numpy as np

from sim2sim.dog27.common import player as p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--duration', type=float, default=25.)
    parser.add_argument('--width', type=float, default=1.2)
    parser.add_argument('--speeds', type=float, nargs='+', default=[.3, .5, .8])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert args.steps > 0 and args.duration > 0 and args.width > .1
    sys.argv = ['staircase-playback', '--map', 'flat', '--no-gui', '--headless']
    config = p.parse_args()
    scene, _, _ = p.build_scene(config)
    spec = mujoco.MjSpec.from_file(str(scene))
    height, tread, start = .20, .30, 1.
    top_start, top_height = start + args.steps * tread, args.steps * height
    for index in range(args.steps):
        h = (index + 1) * height
        spec.worldbody.add_geom(
            name=f'eval_stair_{index + 1}', type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[tread / 2, args.width / 2, h / 2],
            pos=[start + (index + .5) * tread, 0., h / 2],
            friction=[1., .005, .0001],
        )
    spec.worldbody.add_geom(
        name='eval_top_landing', type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[2., args.width / 2, top_height / 2], pos=[top_start + 2., 0., top_height / 2],
        friction=[1., .005, .0001],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    spec.compile()
    spec.to_file(str(args.output.with_suffix('.xml')))
    results = []
    for speed in args.speeds:
        model = spec.compile()
        robot = p.Player(model, config.policy, (0., 0., .5, 0.))
        ids = [model.body(f'{leg}_foot').id for leg in ('FR', 'FL', 'RR', 'RL')]
        hold, stopped, completed, best_hold = 0, False, 0, 0
        trace = []
        peak_x = 0.
        for tick in range(round(args.duration / p.POLICY_DT)):
            robot.step(np.array([0. if stopped else speed, 0., 0.], np.float32))
            if not robot.finite():
                raise RuntimeError('Non-finite playback state')
            wheels = robot.data.xpos[ids]
            bottom = wheels[:, 2] - .097
            quat = robot.data.qpos[3:7]
            upright = 1 - 2 * (quat[1]**2 + quat[2]**2) > .8
            inside = (np.abs(wheels[:, 1]) < args.width / 2 - .05).all()
            for step in range(1, args.steps + 1):
                if upright and inside and (wheels[:, 0] > start + (step - 1) * tread + .05).all() and (bottom > step * height - .04).all():
                    completed = max(completed, step)
            on_top = upright and inside and (wheels[:, 0] > top_start + .05).all() and (bottom > top_height - .04).all() and (bottom < top_height + .08).all()
            stopped |= on_top
            hold = hold + 1 if on_top else 0
            best_hold = max(best_hold, hold)
            peak_x = max(peak_x, float(robot.data.qpos[0]))
            if tick % 50 == 49:
                trace.append({'seconds': round((tick + 1) * p.POLICY_DT, 2),
                              'base_xyz': robot.data.qpos[:3].round(3).tolist(),
                              'all_wheels_cleared_steps': completed})
            if hold * p.POLICY_DT >= 1.:
                break
        result = dict(speed=speed, success=best_hold * p.POLICY_DT >= 1.,
                      steps_cleared_all_wheels=completed, top_hold_seconds=best_hold * p.POLICY_DT,
                      max_base_x=round(peak_x, 3), elapsed_seconds=round((tick + 1) * p.POLICY_DT, 2),
                      final_base_xyz=robot.data.qpos[:3].round(3).tolist(), trace=trace)
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if k != 'trace'}), flush=True)
    report = dict(policy=str(config.policy), sha256=hashlib.sha256(config.policy.read_bytes()).hexdigest(),
                  steps=args.steps, step_height=height, tread=tread, stair_width=args.width,
                  criterion='All four wheels reach top landing, upright, hold 1 s after stop command',
                  results=results)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
