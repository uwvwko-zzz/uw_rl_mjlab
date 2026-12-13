"""Online distillation with one frozen action label per environment."""
from dataclasses import asdict
import os
import json
from pathlib import Path

import torch
from torch import nn
from rsl_rl.models import MLPModel

from .gap_env_cfg import dog27_gap_teacher_runner_cfg
from .platform_env_cfg import dog27_platform_teacher_runner_cfg
from ..stones.stones_runner import StonesVisionRunner
from src.assets.robots.dog27.gap_platform_vision import CAMERA_POS, CAMERA_QUAT, CAMERA_FOVY, VISION_CONTRACT


class RoutedObstacleTeacher(nn.Module):
    is_recurrent = False

    def __init__(self, obs, obs_groups, obs_set, output_dim):
        super().__init__()
        self.gap = self._model(obs, 'gap_teacher', output_dim, dog27_gap_teacher_runner_cfg())
        self.platform = self._model(obs, 'platform_teacher', output_dim, dog27_platform_teacher_runner_cfg())
        self.requires_grad_(False)

    @staticmethod
    def _model(obs, group, output_dim, cfg):
        params = {k: v for k, v in asdict(cfg.actor).items()
                  if k != 'class_name' and not k.startswith(('cnn_', 'rnn_'))}
        return MLPModel(obs, {'teacher': ['actor', group]}, 'teacher', output_dim, **params)

    @torch.no_grad()
    def forward(self, obs):
        return torch.where(obs['route'] > .5, self.platform(obs), self.gap(obs))

    def reset(self, dones=None, hidden_state=None):
        pass

    def get_hidden_state(self):
        return None


class ObstacleStudentRunner(StonesVisionRunner):
    vision_contract = VISION_CONTRACT

    def __init__(self, env, train_cfg, log_dir=None, device='cpu', **kwargs):
        cfg = dict(train_cfg)
        cfg['student'] = cfg['actor']
        cfg['teacher'] = {'class_name': RoutedObstacleTeacher}
        cfg['obs_groups'] = {
            'student': ['actor', 'depth'],
            'teacher': ['actor', 'gap_teacher', 'platform_teacher', 'route'],
        }
        cfg['algorithm'] = {'class_name': 'Distillation', 'learning_rate': 3.e-4,
                            'gradient_length': 8, 'num_learning_epochs': 1, 'max_grad_norm': 1.}
        super().__init__(env, cfg, log_dir, device, **kwargs)
        paths = [os.getenv('DOG27_GAP_TEACHER'), os.getenv('DOG27_PLATFORM_TEACHER')]
        if any(paths) and not all(paths):
            raise ValueError('Set both DOG27_GAP_TEACHER and DOG27_PLATFORM_TEACHER')
        if all(paths):
            self._load_teachers(paths)

    def _load_teachers(self, paths):
        for model, path in zip((self.alg._raw_teacher.gap, self.alg._raw_teacher.platform), paths):
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
            model.load_state_dict(checkpoint['actor_state_dict'], strict=True)
            model.eval()
        self.alg.teacher_loaded = True

    def vision_metadata_overrides(self):
        return dict(camera_pos=json.dumps(CAMERA_POS), camera_quat=json.dumps(CAMERA_QUAT),
                    camera_fovy=str(CAMERA_FOVY))

    def load(self, path, load_cfg=None, **kwargs):
        if load_cfg == {'actor': True}:
            load_cfg = {'student': True}
        return super().load(path, load_cfg=load_cfg, **kwargs)

    def learn(self, *args, **kwargs):
        if not self.alg.teacher_loaded:
            artifacts = Path(__file__).resolve().parents[6] / 'artifacts'
            self._load_teachers((
                artifacts / 'dog27_gap_teacher/80cm_seeded/model_4800.pt',
                artifacts / 'dog27_platform_teacher/model_1400.pt',
            ))
        return super().learn(*args, **kwargs)
