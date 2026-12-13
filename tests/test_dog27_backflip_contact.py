import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from src.tasks.velocity.config.dog27.backflip_contact_env_cfg import launch_score


def test_launch_needs_both_lift_and_pitch_after_curriculum():
    vz = torch.tensor([2.4, 0., 2.4, 1.2, 2.4, -1.])
    momentum = torch.tensor([0., 10., 10., 10., -1., 10.])
    warm = launch_score(vz, momentum, 0.)
    mature = launch_score(vz, momentum, 1.)
    assert warm[0] > warm[1] > 0.
    assert mature[2] > mature[3] > 0.
    assert (mature[[0, 1, 4, 5]] == 0.).all()
    assert torch.isfinite(mature).all()


def test_contact_task_preserves_native_starts_and_motor_limits():
    for play in (False, True):
        cfg = load_env_cfg('Dog27-Backflip-Contact', play=play)
        cmd = cfg.commands['side_roll']
        assert cmd.assisted_fraction == cmd.assisted_floor_fraction == 0.
        assert (cmd.rotation_axis, cmd.rotation_direction) == (1, -1)
        robot = cfg.scene.entities['robot']
        assert robot.collisions and all(rule.conaffinity == 1 for rule in robot.collisions)
        assert robot.articulation.actuators[0].effort_limit == 33.
        sensor = next(s for s in cfg.scene.sensors if s.name == 'backflip_self')
        assert sensor.history_length == cfg.decimation
        assert not {'jump_takeoff', 'pitch_takeoff', 'launch_quality', 'pitch_tuck'} & cfg.rewards.keys()
        assert {'liftoff', 'clean_tuck', 'self_impact', 'deploy', 'recover'} <= cfg.rewards.keys()
        assert cfg.rewards['self_impact'].weight < 0.
    assert load_rl_cfg('Dog27-Backflip-Contact').experiment_name == 'dog27_backflip_contact'
    assert 'liftoff' not in load_env_cfg('Dog27-Backflip-Tuck').rewards
