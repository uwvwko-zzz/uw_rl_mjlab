"""Play a privileged Dog27 gap checkpoint with the Dog27 browser keyboard panel."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
from sim2sim.dog27.common.keyboard import ROOT, run_keyboard_gui
from src.tasks.velocity.config.dog27.gap_platform.gap_env_cfg import dog27_gap_teacher_env_cfg, dog27_gap_teacher_runner_cfg
from src.tasks.velocity.config.dog27.gap_platform.mdp.gap import MAX_WIDTH, MIN_WIDTH, TEACHER_MAX_WIDTH

DEFAULT_CHECKPOINT = ROOT / 'artifacts/dog27_gap_teacher/60cm_recovery/model_3100.pt'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--width-cm', type=float, default=MAX_WIDTH * 100,
                        help='Width of the trench in centimetres')
    parser.add_argument('--device', default=None)
    parser.add_argument('--gui-port', type=int, default=8771)
    parser.add_argument('--no-open-browser', action='store_true')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'找不到模型: {args.checkpoint}')
    width = args.width_cm / 100
    if not MIN_WIDTH <= width <= TEACHER_MAX_WIDTH:
        parser.error(f'--width-cm 必须在 {MIN_WIDTH*100:g}～{TEACHER_MAX_WIDTH*100:g} 之间')

    env_cfg = dog27_gap_teacher_env_cfg(play=True)
    env_cfg.scene.terrain.terrain_generator.sub_terrains['gap'].fixed_width = width
    run_keyboard_gui(env_cfg, dog27_gap_teacher_runner_cfg(), args,
                     title=f'Dog27 沟壑 Teacher · {args.width_cm:g} cm',
                     forward_speed=.40)


if __name__ == '__main__':
    main()
