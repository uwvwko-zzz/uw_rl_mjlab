"""用浏览器 GUI 演示 Dog27 盲爬高台 PT 策略。"""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


import argparse

from sim2sim.dog27.common.keyboard import ROOT, run_keyboard_gui
from src.tasks.velocity.config.dog27.gap_platform.mdp.platform import (
    MIN_HEIGHT,
    TEACHER_LEVELS,
    TEACHER_MAX_HEIGHT,
)
from src.tasks.velocity.config.dog27.platform_blind.env_cfg import dog27_platform_blind_env_cfg
from src.tasks.velocity.config.dog27.platform_blind.rl_cfg import dog27_platform_blind_runner_cfg

DEFAULT_CHECKPOINT = ROOT / 'logs/dog_27/platform_blind/model_6000.pt'
MIN_CM = round(MIN_HEIGHT * 100)
MAX_CM = round(TEACHER_MAX_HEIGHT * 100)
STEP_CM = (MAX_CM - MIN_CM) // (TEACHER_LEVELS - 1)
HEIGHT_LEVELS = {
    height: level
    for level, height in enumerate(range(MIN_CM, MAX_CM + 1, STEP_CM))
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--height-cm', type=int, default=70, choices=HEIGHT_LEVELS)
    parser.add_argument('--device')
    parser.add_argument('--gui-port', type=int, default=8772)
    parser.add_argument('--no-open-browser', action='store_true')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'找不到模型: {args.checkpoint}')

    env_cfg = dog27_platform_blind_env_cfg(play=True)
    env_cfg.terminations.clear()
    generator = env_cfg.scene.terrain.terrain_generator
    generator.num_rows = TEACHER_LEVELS
    tile = generator.sub_terrains['platform']
    tile.fixed_height = None
    tile.max_height = TEACHER_MAX_HEIGHT
    print(f'[模型] {args.checkpoint.resolve()} | 初始台高 {args.height_cm} cm', flush=True)
    run_keyboard_gui(
        env_cfg, dog27_platform_blind_runner_cfg(), args,
        title='Dog27 盲爬高台', forward_speed=.50,
        terrain_height_slider=(args.height_cm, HEIGHT_LEVELS),
    )


if __name__ == '__main__':
    main()
