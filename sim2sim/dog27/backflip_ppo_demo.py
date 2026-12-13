"""用浏览器演示 Dog27 PPO 后空翻，按 H 触发一次。"""

from greeting_gui import ROOT, parse_demo_args, run_one_shot_demo

from src.tasks.velocity.config.dog27.backflip_ppo_env_cfg import (
    dog27_backflip_ppo_env_cfg,
    dog27_backflip_ppo_runner_cfg,
)

from src.tasks.velocity.config.dog27.backflip_contact_env_cfg import (
    dog27_backflip_contact_env_cfg, dog27_backflip_contact_runner_cfg,
)

from src.tasks.velocity.config.dog27.backflip_clearance_env_cfg import (
    dog27_backflip_clearance_env_cfg, dog27_backflip_clearance_runner_cfg,
)

from src.tasks.velocity.config.dog27.backflip_fold_env_cfg import (
    dog27_backflip_fold_env_cfg, dog27_backflip_fold_runner_cfg,
)

from src.tasks.velocity.config.dog27.backflip_clean_env_cfg import (
    dog27_backflip_clean_env_cfg, dog27_backflip_clean_runner_cfg,
)

from src.tasks.velocity.config.dog27.backflip_arc_env_cfg import (
    dog27_backflip_arc_env_cfg, dog27_backflip_arc_runner_cfg,
)

from src.tasks.velocity.config.dog27.backflip_arc_idle_env_cfg import (
    dog27_backflip_arc_idle_env_cfg, dog27_backflip_arc_idle_runner_cfg,
)

RUN_ROOT = ROOT / 'logs/rsl_rl/dog27_backflip_ppo'


def latest_checkpoint():
    checkpoints = [
        path for root in (RUN_ROOT, RUN_ROOT.parent / 'dog27_backflip_tuck',
                          RUN_ROOT.parent / 'dog27_backflip_contact',
                          RUN_ROOT.parent / 'dog27_backflip_clearance',
                          RUN_ROOT.parent / 'dog27_backflip_fold',
                          RUN_ROOT.parent / 'dog27_backflip_clean',
                          RUN_ROOT.parent / 'dog27_backflip_arc',
                          RUN_ROOT.parent / 'dog27_backflip_arc_idle')
        for path in root.glob('*/model_*.pt')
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
    contact = 'dog27_backflip_contact' in args.checkpoint.resolve().parts
    env_cfg = dog27_backflip_contact_env_cfg if contact else dog27_backflip_ppo_env_cfg
    runner_cfg = dog27_backflip_contact_runner_cfg if contact else dog27_backflip_ppo_runner_cfg
    if 'dog27_backflip_clearance' in args.checkpoint.resolve().parts:
        env_cfg = dog27_backflip_clearance_env_cfg
        runner_cfg = dog27_backflip_clearance_runner_cfg
    if 'dog27_backflip_fold' in args.checkpoint.resolve().parts:
        env_cfg = dog27_backflip_fold_env_cfg
        runner_cfg = dog27_backflip_fold_runner_cfg
    if 'dog27_backflip_clean' in args.checkpoint.resolve().parts:
        env_cfg = dog27_backflip_clean_env_cfg
        runner_cfg = dog27_backflip_clean_runner_cfg
    if 'dog27_backflip_arc' in args.checkpoint.resolve().parts:
        env_cfg = dog27_backflip_arc_env_cfg
        runner_cfg = dog27_backflip_arc_runner_cfg
    if 'dog27_backflip_arc_idle' in args.checkpoint.resolve().parts:
        env_cfg = dog27_backflip_arc_idle_env_cfg
        runner_cfg = dog27_backflip_arc_idle_runner_cfg
    run_one_shot_demo(
        args, env_cfg(play=True), runner_cfg(),
        command_name='side_roll', camera_azimuth=90.,
    )


if __name__ == '__main__':
    main()
