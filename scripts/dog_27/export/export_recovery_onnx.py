"""Export a Dog27-Recovery checkpoint and validate the ONNX action output."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import onnx
import torch

from sim2sim.dog27.recovery.recovery_sim2sim import load_actor, load_onnx_actor, policy_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('checkpoint_path', type=Path, nargs='?')
    source.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint or args.checkpoint_path
    output = args.output or checkpoint.with_suffix('.onnx')
    output.parent.mkdir(parents=True, exist_ok=True)
    actor = load_actor(checkpoint)
    torch.onnx.export(actor, (torch.zeros(1, 230),), str(output), input_names=['obs'],
                      output_names=['actions'], opset_version=18, dynamo=False)
    model = onnx.load(output)
    onnx.helper.set_model_props(model, policy_metadata() | {'checkpoint': checkpoint.name})
    onnx.checker.check_model(model)
    onnx.save(model, output)

    infer = load_onnx_actor(output)
    rng = np.random.default_rng(42)
    max_error = 0.
    with torch.inference_mode():
        for _ in range(16):
            obs = rng.normal(0., .5, (1, 230)).astype(np.float32)
            expected = actor(torch.from_numpy(obs)).numpy()
            actual = infer(obs)
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
            max_error = max(max_error, float(np.max(np.abs(actual - expected))))
    print(f'{output} | PT/ONNX maximum action error: {max_error:.2e}')


if __name__ == '__main__':
    main()
