"""Export a Dog27-Flat-Posture checkpoint, including sim2sim metadata.

Example (run from any directory):
    python export_posture_onnx.py /path/to/model_10000.pt
    python export_posture_onnx.py /path/to/model_10000.pt -o /path/to/policy.onnx

Default output: policy_10000.onnx next to model_10000.pt.
Uses the same mjlab/RSL-RL exporter as training; no training is performed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MUJOCO_GL', 'egl')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint', type=Path, help='Dog27-Flat-Posture model_*.pt')
    parser.add_argument('-o', '--output', type=Path, help='Output .onnx path (default: beside checkpoint)')
    parser.add_argument('--device', default=None, help='Environment device, default cuda:0 when available')
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        parser.error(f'Checkpoint not found: {checkpoint}')
    stem = checkpoint.stem.replace('model_', 'policy_', 1)
    if stem == checkpoint.stem:
        stem += '_policy'
    output = (args.output or checkpoint.with_name(stem + '.onnx')).expanduser().resolve()
    if output.suffix.lower() != '.onnx':
        parser.error('Output must have the .onnx extension')

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import src.tasks  # noqa: F401 -- registers the task
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    task = 'Dog27-Flat-Posture'
    device = args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = 1
    # Export needs model dimensions/metadata only, not randomization or rendering.
    cfg.events = {}
    for command in cfg.commands.values():
        command.debug_vis = False
    print(f'Checkpoint: {checkpoint}\nTask: {task}\nDevice: {device}', flush=True)
    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        agent = load_rl_cfg(task)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
        runner = runner_cls(wrapped, asdict(agent), device=device)
        runner.load(str(checkpoint), load_cfg={'actor': True}, strict=True, map_location=device)
        metadata = get_base_metadata(env, str(checkpoint))
        metadata.update({'task': task, 'checkpoint': checkpoint.name})
        # Write and verify a temporary export before replacing the destination.
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.posture_export_', dir=output.parent) as temp:
            candidate = Path(temp) / 'policy.onnx'
            runner.export_policy_to_onnx(temp, candidate.name)
            attach_metadata_to_onnx(str(candidate), metadata)
            onnx.checker.check_model(str(candidate))
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(candidate), sess_options=options,
                                           providers=['CPUExecutionProvider'])
            inp, out = session.get_inputs()[0], session.get_outputs()[0]
            if inp.shape != [1, 285] or out.shape != [1, 16]:
                raise ValueError(f'Expected [1,285] -> [1,16], got {inp.shape} -> {out.shape}')
            reference = runner.alg.get_policy().as_onnx(verbose=False).cpu().eval()
            rng = np.random.default_rng(42)
            max_error = 0.
            with torch.inference_mode():
                for obs in [np.zeros((1,285), np.float32)] + [rng.normal(size=(1,285)).astype(np.float32) for _ in range(8)]:
                    expected = reference(torch.from_numpy(obs)).numpy()
                    actual = session.run([out.name], {inp.name: obs})[0]
                    if not np.isfinite(actual).all():
                        raise ValueError('Exported policy produced non-finite actions')
                    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
                    max_error = max(max_error, float(np.max(np.abs(actual-expected))))
            os.replace(candidate, output)
        print(f'Exported: {output}\nVerified: 285 inputs -> 16 actions; max PT/ONNX error {max_error:.3g}', flush=True)
        print(f'Demo: python {ROOT / "sim2sim/dog27/posture/posture_sim2sim.py"} --policy "{output}"', flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
