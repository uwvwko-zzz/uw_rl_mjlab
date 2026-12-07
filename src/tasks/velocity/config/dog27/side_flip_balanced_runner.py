"""Keep a frozen idle reference during Dog27 heading fine-tuning."""

from copy import deepcopy
from pathlib import Path

import torch

from src.tasks.velocity.rl import VelocityOnPolicyRunner


class SideFlipBalancedRunner(VelocityOnPolicyRunner):
    def attach_idle_teacher(self):
        env = self.env.unwrapped
        path = Path(env.command_manager.get_term('side_roll').cfg.idle_teacher_checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f'Idle reference checkpoint not found: {path}')
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        teacher = deepcopy(self.alg.get_policy())
        teacher.load_state_dict(checkpoint['actor_state_dict'], strict=True)
        env.side_flip_idle_teacher = teacher.eval().requires_grad_(False)

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        self.attach_idle_teacher()
        return super().learn(num_learning_iterations, init_at_random_ep_len)
