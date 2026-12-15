"""Export and numerically verify a joint obstacle Student checkpoint."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import onnx
import onnxruntime as ort
import torch
from tensordict import TensorDict
from rsl_rl.models import CNNModel

from src.assets.robots.dog27.gap_platform_vision import (
    CAMERA_FOVY, CAMERA_POS, CAMERA_QUAT, VISION_CONTRACT,
)
from src.assets.robots.dog27.stones_vision import DEPTH_HISTORY_LAGS
from src.tasks.velocity.config.dog27.gap_platform.obstacle_student_env_cfg import dog27_obstacle_student_runner_cfg
from src.tasks.velocity.config.dog27.stones.stones_runner import vision_metadata
from sim2sim.dog27.common.player import robot_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.checkpoint.with_suffix('.onnx')
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    params = {k: v for k, v in asdict(dog27_obstacle_student_runner_cfg().actor).items()
              if k != 'class_name' and not k.startswith('rnn_')}
    shapes = {'actor': (1, 265), 'depth': (1, 4, 48, 64)}
    obs = TensorDict({k: torch.zeros(shape) for k, shape in shapes.items()}, batch_size=[1])
    actor = CNNModel(obs, {'student': ['actor', 'depth']}, 'student', 16, **params)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    actor.load_state_dict(saved['student_state_dict'], strict=True)
    actor.eval()
    wrapper = actor.as_onnx().eval()
    torch.onnx.export(wrapper, wrapper.get_dummy_inputs(), str(output),
                      input_names=wrapper.input_names, output_names=wrapper.output_names,
                      opset_version=18, dynamo=False)
    p = robot_profile()
    model = onnx.load(output)
    meta = vision_metadata()
    meta.update(policy_contract=VISION_CONTRACT, camera_pos=json.dumps(CAMERA_POS),
                camera_quat=json.dumps(CAMERA_QUAT), camera_fovy=str(CAMERA_FOVY),
                depth_shape=json.dumps(shapes['depth']), depth_history_lags=json.dumps(DEPTH_HISTORY_LAGS),
                checkpoint=args.checkpoint.name, joint_names=','.join((*p.leg_joints, *p.wheel_joints)),
                default_joint_pos=','.join(map(str, (*p.default_q, 0., 0., 0., 0.))),
                action_scale=','.join(map(str, np.broadcast_to(p.leg_scale, (12,)))),
                observation_names='base_ang_vel,projected_gravity,command,joint_pos,joint_vel,wheel_joint_vel,actions',
                observation_terms_history_length=','.join(['5'] * 7))
    onnx.helper.set_model_props(model, meta)
    onnx.checker.check_model(model)
    onnx.save(model, output)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(output), sess_options=options, providers=['CPUExecutionProvider'])
    rng = np.random.default_rng(42)
    max_error = 0.
    for _ in range(8):
        proprio = rng.normal(0., .25, shapes['actor']).astype(np.float32)
        depth = rng.uniform(.017, 1., shapes['depth']).astype(np.float32)
        got = session.run(None, {'obs': proprio, 'depth': depth})[0]
        with torch.no_grad():
            expected = wrapper(torch.from_numpy(proprio), torch.from_numpy(depth)).numpy()
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-5)
        max_error = max(max_error, float(np.max(np.abs(got-expected))))
    print(f'{output} | max PT/ONNX action error {max_error:.2g}')


if __name__ == '__main__':
    main()
