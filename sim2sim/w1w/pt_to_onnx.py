"""Export HIMLoco W1W estimator + actor; no Isaac Gym or training repo needed."""
from pathlib import Path
import argparse
from collections import OrderedDict
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from sim2sim.w1w.interface import CONFIG, HERE, contract, contract_hash


def make_mlp(state, prefix, activation):
    weights = sorted((int(k[len(prefix):].split(".")[0]), v)
        for k, v in state.items()
        if k.startswith(prefix) and k.endswith(".weight") and v.ndim == 2)
    if not weights or [i for i, _ in weights] != list(range(0, 2 * len(weights), 2)):
        raise ValueError(f"Unsupported Sequential layout: {prefix}")
    activations = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh,
                   "selu": nn.SELU, "leaky_relu": nn.LeakyReLU}
    if activation not in activations:
        raise ValueError(f"Unsupported activation {activation}")
    layers = OrderedDict()
    for index, weight in weights:
        layers[str(index)] = nn.Linear(weight.shape[1], weight.shape[0])
        if index != weights[-1][0]:
            layers[str(index + 1)] = activations[activation]()
    mlp = nn.Sequential(layers)
    mlp.load_state_dict({k[len(prefix):]: v for k, v in state.items()
                         if k.startswith(prefix)}, strict=True)
    return mlp


class HIMPolicy(nn.Module):
    def __init__(self, state, activation="elu"):
        super().__init__()
        self.encoder = make_mlp(state, "estimator.encoder.", activation)
        self.actor = make_mlp(state, "actor.", activation)
        latent = self.encoder[-1].out_features - 3
        if (self.encoder[0].in_features, self.actor[0].in_features - latent - 3,
                self.actor[-1].out_features) != (348, 58, 16):
            raise ValueError("This converter requires HIMLoco W1W 58×6 -> 16; mjlab checkpoints are incompatible")

    def forward(self, history):
        estimate = self.encoder(history)
        velocity = estimate[:, :3]
        latent = F.normalize(estimate[:, 3:], p=2, dim=-1)
        return self.actor(torch.cat((history[:, :58], velocity, latent), dim=-1))


def export(checkpoint, output=None, config_path=None, activation=None):
    checkpoint = Path(checkpoint).expanduser().resolve()
    output = Path(output).expanduser().resolve() if output else checkpoint.with_suffix(".onnx")
    if output == checkpoint or output.suffix.lower() != ".onnx":
        raise ValueError("Output must be a separate .onnx file")
    adjacent = checkpoint.parent / "config_snapshot/env_cfg.json"
    config_path = Path(config_path) if config_path else adjacent if adjacent.is_file() else HERE / "training_config.json"
    config = json.loads(config_path.read_text())
    if contract_hash(config) != contract_hash(CONFIG):
        raise ValueError("Checkpoint configuration differs from this W1W playback profile; do not mix action/observation conventions")
    train_path = config_path.parent / "train_cfg.json"
    train_config = json.loads(train_path.read_text()) if train_path.is_file() else {}
    activation = activation or train_config.get("policy", {}).get("activation", "elu")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "model_state_dict" not in saved:
        raise ValueError("Expected HIMLoco checkpoint with model_state_dict (actor + estimator.encoder)")
    policy = HIMPolicy(saved["model_state_dict"], activation).eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(policy, torch.zeros(1, 348), str(output),
        input_names=["obs_history"], output_names=["actions"],
        dynamic_axes={"obs_history": {0: "batch"}, "actions": {0: "batch"}},
        opset_version=17, dynamo=False)
    metadata = {
        "policy_family": "HIMLoco-W1W",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "training_iteration": str(saved.get("iter", "unknown")),
        "activation": activation,
        "w1w_contract_sha256": contract_hash(config),
        "w1w_contract": json.dumps(contract(config), sort_keys=True),
    }
    source = checkpoint.parent / "SOURCE.json"
    if source.is_file():
        metadata["training_source"] = source.read_text()
    graph = onnx.load(str(output))
    onnx.helper.set_model_props(graph, metadata)
    onnx.checker.check_model(graph)
    onnx.save(graph, str(output))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    runtime = ort.InferenceSession(str(output), sess_options=options, providers=["CPUExecutionProvider"])
    generator = torch.Generator().manual_seed(20261019)
    worst = 0.
    for batch, scale in [(1, 0.), (1, .1), (1, 1.), (1, 10.), (3, 1.)]:
        history = torch.randn(batch, 348, generator=generator) * scale
        with torch.no_grad():
            expected = policy(history).numpy()
        actual = runtime.run(None, {"obs_history": history.numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-5)
        worst = max(worst, float(np.abs(actual - expected).max()))
    report = dict(metadata, output=str(output), max_pytorch_onnx_error=worst,
                  onnx_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    output.with_suffix(".export.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"[config] {config_path}\n[exported] {output}\n[verified] [batch,348] -> [batch,16], max error={worst:.3g}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--pt", required=True, type=Path)
    parser.add_argument("--output", "--onnx", type=Path)
    parser.add_argument("--config", type=Path, help="Training env_cfg.json; auto-detect config_snapshot beside PT")
    parser.add_argument("--activation", choices=["elu", "relu", "tanh", "selu", "leaky_relu"])
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.config, args.activation)


if __name__ == "__main__":
    main()
