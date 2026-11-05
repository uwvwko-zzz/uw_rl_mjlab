import os
from pathlib import Path

import wandb

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from mjlab.rl.runner import MjlabOnPolicyRunner


class VelocityOnPolicyRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def save(self, path: str, infos=None):
    super().save(path, infos)
    policy_path = str(Path(path).parent)
    filename = "policy.onnx"
    self.export_policy_to_onnx(policy_path, filename)
    logger_cfg = self.cfg.get("logger", "tensorboard")
    logger_name = logger_cfg if isinstance(logger_cfg, str) else logger_cfg["class_name"]
    is_wandb = logger_name == "wandb" or logger_name.split(".")[-1] == "WandbLogWriter"
    run_name: str = (
      wandb.run.name if is_wandb and wandb.run else "local"
    )  # type: ignore[assignment]
    onnx_path = os.path.join(policy_path, filename)
    metadata = get_base_metadata(self.env.unwrapped, run_name)
    attach_metadata_to_onnx(onnx_path, metadata)
    if is_wandb and self.cfg.get("upload_model", True):
      wandb.save(onnx_path, base_path=policy_path)
