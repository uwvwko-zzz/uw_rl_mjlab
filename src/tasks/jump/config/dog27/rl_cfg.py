from src.tasks.velocity.config.dog27.locomotion.rl_cfg import dog27_blind_ppo_runner_cfg


def dog27_runjump_ppo_cfg():
    cfg=dog27_blind_ppo_runner_cfg()
    cfg.experiment_name='dog27_standing_jump_distance'
    cfg.max_iterations=40000
    cfg.algorithm.max_grad_norm=1.0
    cfg.actor.distribution_cfg['init_std']=.4
    return cfg
