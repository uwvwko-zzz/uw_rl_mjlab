"""按 H 演示 Dog27 侧空翻。默认加载 DefaultIdle 归档模型。"""

import os
import sys
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sim2sim.dog27.common.player import ROOT
from sim2sim.dog27.common.one_shot import parse_demo_args, run_one_shot_demo
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
import src.tasks  # noqa: F401


def main():
    checkpoint = ROOT / "logs/dog_27/side_flip/model_199.pt"
    args = parse_demo_args(__doc__, checkpoint, 8780)
    task = "Dog27-SideFlip-DefaultIdle"
    for suffix in ("", "-Stable", "-EarlyHeading", "-Aligned"):
        candidate = "Dog27-SideFlip" + suffix
        if load_rl_cfg(candidate).experiment_name in args.checkpoint.resolve().parts:
            task = candidate
            break
    run_one_shot_demo(
        args, load_env_cfg(task, play=True), load_rl_cfg(task),
        command_name="side_roll", camera_azimuth=155.,
    )


if __name__ == "__main__":
    main()
