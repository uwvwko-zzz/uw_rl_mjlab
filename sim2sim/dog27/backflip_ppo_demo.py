"""按 H 演示 Dog27 后空翻。默认加载 Arc-Idle 归档模型。"""
import torch
from greeting_gui import ROOT, parse_demo_args, run_one_shot_demo
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
import src.tasks  # noqa: F401


def main():
    checkpoint = ROOT / "logs/dog_27/backflip/model_450.pt"
    args = parse_demo_args(__doc__, checkpoint, 8777)
    task = "Dog27-Backflip-Arc"
    # A plain Arc actor loaded as Arc-Idle would get an untrained idle expert.
    actor = torch.load(args.checkpoint, map_location="meta", weights_only=True)["actor_state_dict"]
    if "mlp.idle.0.weight" in actor:
        task += "-Idle"
    run_one_shot_demo(
        args, load_env_cfg(task, play=True), load_rl_cfg(task),
        command_name="side_roll", camera_azimuth=90.,
    )


if __name__ == "__main__":
    main()
