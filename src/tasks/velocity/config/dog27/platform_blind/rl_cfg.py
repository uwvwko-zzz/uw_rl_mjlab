from ..locomotion.rl_cfg import dog27_blind_ppo_runner_cfg


def dog27_platform_blind_runner_cfg():
    cfg = dog27_blind_ppo_runner_cfg()
    cfg.experiment_name = "dog27_platform_blind"
    return cfg
