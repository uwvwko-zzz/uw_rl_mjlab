"""在 mjlab 中用浏览器 GUI 回放 Dog27 双腿站立 PT 模型。"""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse

from sim2sim.dog27.common.keyboard import run_keyboard_gui
from runtime_control import ActionSpec
from src.tasks.velocity.config.dog27.biped.biped_env_cfg import (
    BIPED_LONGITUDINAL_LIMIT, dog27_biped_env_cfg, dog27_biped_runner_cfg,
)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='B 切换四轮与双后轮站立，W/S 前后，A/D 横移，Q/E 转向，松手归零。',
    )
    parser.add_argument('--checkpoint', '--pt', type=Path, required=True, help='PT 模型路径')
    parser.add_argument('--device', default=None)
    parser.add_argument('--gui-port', type=int, default=8778)
    parser.add_argument('--no-open-browser', action='store_true')
    parser.add_argument('--seed', type=int, default=42, help='回放随机种子')
    parser.add_argument('--keep-fallen', action='store_true', help='摔倒后留在原地，使用面板手动重置')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'找不到模型: {args.checkpoint}')
    env_cfg = dog27_biped_env_cfg(play=True)
    env_cfg.seed = args.seed
    if args.keep_fallen:
        env_cfg.terminations.clear()
    run_keyboard_gui(
        env_cfg, dog27_biped_runner_cfg(), args,
        title=f'Dog27 四轮 / 双后轮站立 · {args.checkpoint.stem}', forward_speed=.30,
        posture_toggle=ActionSpec('biped_toggle', '切换四轮 / 双后轮', 'b'),
        longitudinal_limit=BIPED_LONGITUDINAL_LIMIT,
    )


if __name__ == '__main__':
    main()
