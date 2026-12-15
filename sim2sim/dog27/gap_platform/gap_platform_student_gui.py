"""Play the joint gap/platform Student with its real depth input."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse

from sim2sim.dog27.common.keyboard import ROOT, run_keyboard_gui
from src.tasks.velocity.config.dog27.gap_platform.obstacle_student_env_cfg import (
    dog27_obstacle_student_env_cfg, dog27_obstacle_student_runner_cfg,
)
from src.tasks.velocity.config.dog27.gap_platform.mdp import gap, platform

DEFAULT_CHECKPOINT = ROOT / 'logs/dog_27/gap_platform/model_1900.pt'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--terrain', choices=('gap', 'platform'), default='gap')
    parser.add_argument('--size-cm', type=float, help='沟宽或台高，默认使用最大尺寸')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--device')
    parser.add_argument('--gui-port', type=int, default=8773)
    parser.add_argument('--no-open-browser', action='store_true')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'找不到模型: {args.checkpoint}')

    is_gap = args.terrain == 'gap'
    low, high = ((gap.MIN_WIDTH, gap.TEACHER_MAX_WIDTH) if is_gap else
                 (platform.MIN_HEIGHT, platform.TEACHER_MAX_HEIGHT))
    size = high if args.size_cm is None else args.size_cm / 100
    if not low <= size <= high:
        parser.error(f'--size-cm 必须在 {low*100:g}～{high*100:g} 之间')
    cfg = dog27_obstacle_student_env_cfg(play=True)
    for name, tile in cfg.scene.terrain.terrain_generator.sub_terrains.items():
        tile.proportion = float(name == args.terrain)
    tile = cfg.scene.terrain.terrain_generator.sub_terrains[args.terrain]
    if is_gap:
        tile.fixed_width = size
    else:
        tile.fixed_height = size
    label = '沟壑' if is_gap else '高台'
    print(f'[模型] {args.checkpoint.resolve()} | {label} {size*100:g} cm', flush=True)
    run_keyboard_gui(cfg, dog27_obstacle_student_runner_cfg(), args,
                     title=f'Dog27 Student · {label} {size*100:g} cm',
                     forward_speed=.50, student=True)


if __name__ == '__main__':
    main()
