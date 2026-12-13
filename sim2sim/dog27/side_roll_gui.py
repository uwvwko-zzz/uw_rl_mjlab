"""用浏览器回放 Dog27 侧滚 PT 策略。"""

from greeting_gui import ROOT, parse_demo_args, run_one_shot_demo

from src.tasks.velocity.config.dog27.side_roll.side_roll_env_cfg import (
    dog27_side_roll_env_cfg,
    dog27_side_roll_runner_cfg,
)

DEFAULT_CHECKPOINT = ROOT / 'logs/rsl_rl/dog27_side_roll/2026-12-04_11-51-56/model_2100.pt'


def main():
    args = parse_demo_args(__doc__, DEFAULT_CHECKPOINT, 8779)
    run_one_shot_demo(
        args, dog27_side_roll_env_cfg(play=True), dog27_side_roll_runner_cfg(),
        command_name='side_roll', camera_azimuth=155.,
    )


if __name__ == '__main__':
    main()
