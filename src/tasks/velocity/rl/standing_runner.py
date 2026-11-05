"""Keep an ONNX snapshot paired with every standing-training checkpoint."""
from pathlib import Path
import shutil
from .runner import VelocityOnPolicyRunner


class StandingOnPolicyRunner(VelocityOnPolicyRunner):
    def save(self, path, infos=None):
        super().save(path, infos)
        path = Path(path)
        shutil.copy2(path.parent/'policy.onnx', path.with_name(path.stem.replace('model_', 'policy_')+'.onnx'))
