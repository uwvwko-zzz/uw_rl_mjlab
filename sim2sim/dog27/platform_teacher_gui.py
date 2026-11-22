"""Play the Dog27 high-platform Teacher with browser keyboard controls."""
import argparse
from pathlib import Path

from gap_teacher_gui import ROOT, run_keyboard_gui
from src.tasks.velocity.config.dog27.platform_env_cfg import (
    dog27_platform_teacher_env_cfg, dog27_platform_teacher_runner_cfg,
)
from src.tasks.velocity.config.dog27.mdp.platform import MAX_HEIGHT, MIN_HEIGHT, TEACHER_MAX_HEIGHT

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
    height = args.height_cm / 100
    if not MIN_HEIGHT <= height <= TEACHER_MAX_HEIGHT:
        parser.error(f'--height-cm 必须在 {MIN_HEIGHT*100:g}～{TEACHER_MAX_HEIGHT*100:g} 之间')
    env_cfg = dog27_platform_teacher_env_cfg(play=True, descent=args.descent)
    env_cfg.scene.terrain.terrain_generator.sub_terrains['descent' if args.descent else 'platform'].fixed_height = height
    print(f'[模型] {args.checkpoint.resolve()} | 台高 {args.height_cm:g} cm', flush=True)
    run_keyboard_gui(env_cfg, dog27_platform_teacher_runner_cfg(), args,
                     title=f'Dog27 高台 Teacher · {args.height_cm:g} cm', forward_speed=.50)


if __name__ == '__main__':
    main()
