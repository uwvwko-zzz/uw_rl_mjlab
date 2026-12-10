"""用浏览器演示 Dog27 PPO 后空翻，按 H 触发一次。"""

from greeting_gui import ROOT, parse_demo_args, run_one_shot_demo

from src.tasks.velocity.config.dog27.backflip_ppo_env_cfg import (
    dog27_backflip_ppo_env_cfg,
    dog27_backflip_ppo_runner_cfg,
)

RUN_ROOT = ROOT / 'logs/rsl_rl/dog27_backflip_ppo'


def latest_checkpoint():
    checkpoints = [
        path for path in RUN_ROOT.glob('*/model_*.pt')
        if path.is_file() and path.stem.removeprefix('model_').isdigit()
    ]
    return max(
        checkpoints,
        key=lambda path: (path.parent.name, int(path.stem.removeprefix('model_'))),
        default=RUN_ROOT / 'model.pt',
    )


def main():
    args = parse_demo_args(__doc__, latest_checkpoint(), 8777)
    print(f'[checkpoint] {args.checkpoint.resolve()}', flush=True)
    run_one_shot_demo(
        args, dog27_backflip_ppo_env_cfg(play=True), dog27_backflip_ppo_runner_cfg(),
        command_name='side_roll', camera_azimuth=90.,
    )


if __name__ == '__main__':
    main()
