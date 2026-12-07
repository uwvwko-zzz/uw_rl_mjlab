"""用浏览器回放 Dog27 侧空翻 PT 策略。"""

from greeting_gui import ROOT, parse_demo_args, run_one_shot_demo

from src.tasks.velocity.config.dog27.side_flip_env_cfg import (
    dog27_side_flip_env_cfg,
    dog27_side_flip_runner_cfg,
)

DEFAULT_CHECKPOINT = ROOT / 'logs/rsl_rl/dog27_side_flip_33nm/2026-12-07_16-20-20/model_2300.pt'


def configure_parser(parser):
    parser.add_argument('--boosted', action='store_true', help='使用提高腿部扭矩和目标限速的仿真参数')


def main():
    args = parse_demo_args(__doc__, DEFAULT_CHECKPOINT, 8780, configure_parser=configure_parser)
    run_one_shot_demo(
        args, dog27_side_flip_env_cfg(play=True, boosted=args.boosted),
        dog27_side_flip_runner_cfg(boosted=args.boosted),
        command_name='side_roll', camera_azimuth=155.,
    )


if __name__ == '__main__':
    main()
