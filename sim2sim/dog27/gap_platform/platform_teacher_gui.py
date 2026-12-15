"""Play the Dog27 high-platform Teacher with browser keyboard controls."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse

from sim2sim.dog27.common.keyboard import ROOT, run_keyboard_gui
from src.tasks.velocity.config.dog27.gap_platform.platform_env_cfg import (
    dog27_platform_teacher_env_cfg, dog27_platform_teacher_runner_cfg,
)
from src.tasks.velocity.config.dog27.gap_platform.mdp.platform import MAX_HEIGHT, MIN_HEIGHT, TEACHER_LEVELS, TEACHER_MAX_HEIGHT

HEIGHT_STEP_CM = 5
HEIGHT_LEVELS = {
    cm: (cm - round(MIN_HEIGHT * 100)) // HEIGHT_STEP_CM
    for cm in range(40, round(TEACHER_MAX_HEIGHT * 100) + 1, HEIGHT_STEP_CM)
}
DEFAULT_CHECKPOINT = ROOT / 'artifacts/dog27_platform_teacher/raised_scan/model_4200.pt'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--descent', action='store_true', help='台上起步并面向台沿')
    parser.add_argument('--height-cm', type=float, default=MAX_HEIGHT * 100)
    parser.add_argument('--device')
    parser.add_argument('--gui-port', type=int, default=8772)
    parser.add_argument('--no-open-browser', action='store_true')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'找不到模型: {args.checkpoint}')
    if args.height_cm not in HEIGHT_LEVELS:
        parser.error('--height-cm 必须在 40～100 cm 之间，以 5 cm 为步长')
    env_cfg = dog27_platform_teacher_env_cfg(play=True, descent=args.descent)
    env_cfg.terminations.clear()
    generator = env_cfg.scene.terrain.terrain_generator
    generator.num_rows = TEACHER_LEVELS
    tile = generator.sub_terrains['descent' if args.descent else 'platform']
    tile.fixed_height = None
    tile.max_height = TEACHER_MAX_HEIGHT
    print(f'[模型] {args.checkpoint.resolve()} | 初始台高 {args.height_cm:g} cm', flush=True)
    run_keyboard_gui(env_cfg, dog27_platform_teacher_runner_cfg(), args,
                     title='Dog27 高台 Teacher', forward_speed=.50,
                     terrain_height_slider=(args.height_cm, HEIGHT_LEVELS))


if __name__ == '__main__':
    main()
