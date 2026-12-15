"""用浏览器回放 Dog27 侧滚 PT 策略。"""

import os
import sys
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


from sim2sim.dog27.common.player import ROOT
from sim2sim.dog27.common.one_shot import parse_demo_args, run_one_shot_demo

from src.tasks.velocity.config.dog27.side_roll.side_roll_env_cfg import (
    dog27_side_roll_env_cfg,
    dog27_side_roll_runner_cfg,
)

DEFAULT_CHECKPOINT = ROOT / 'logs/dog_27/side_roll/model_3000.pt'


def main():
    args = parse_demo_args(__doc__, DEFAULT_CHECKPOINT, 8779)
    run_one_shot_demo(
        args, dog27_side_roll_env_cfg(play=True), dog27_side_roll_runner_cfg(),
        command_name='side_roll', camera_azimuth=155.,
    )


if __name__ == '__main__':
    main()
