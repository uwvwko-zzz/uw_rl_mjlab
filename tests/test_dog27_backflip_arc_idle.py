import torch
from rsl_rl.models.mlp_model import MLPModel
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from src.tasks.velocity.config.dog27.backflip.backflip_arc_idle_env_cfg import ArcIdleActor


def test_arc_idle_frozen_weights_and_command_routing():
    obs = {'actor': torch.randn(8, 255)}
    obs['actor'][:, -5] = torch.arange(8) % 2
    args = (obs, {'actor': ['actor']}, 'actor', 12)

    def make(cls):
        return cls(*args, hidden_dims=[512, 256, 128], obs_normalization=True,
                   distribution_cfg={'class_name': 'GaussianDistribution', 'init_std': .05})

    teacher = make(MLPModel)
    teacher.update_normalization(obs)
    model = make(ArcIdleActor)
    model.load_state_dict(teacher.state_dict())
    expected = teacher(obs)[1::2].detach()
    out = model(obs)
    torch.testing.assert_close(out[1::2], expected)
    assert not out[::2].count_nonzero()
    out.sum().backward()
    assert all(p.grad is None for p in model.mlp.flip.parameters())
    assert model.mlp.idle[-1].bias.grad.abs().sum() > 0
    with torch.no_grad():
        model.mlp.idle[-1].bias.fill_(.2)
        model.update_normalization({'actor': obs['actor'] + 10})
    restored = make(ArcIdleActor)
    restored.load_state_dict(model.state_dict())
    out = restored(obs)
    torch.testing.assert_close(out[1::2], expected)
    assert (out[::2].abs() > 0).all()
    torch.testing.assert_close(restored.as_onnx(False)(obs['actor']), out)


def test_arc_idle_retains_flip_and_observes_post_landing():
    task = 'Dog27-Backflip-Arc-Idle'
    cfg = load_env_cfg(task)
    base = load_env_cfg('Dog27-Backflip-Arc')
    assert 'flip_completed' in base.terminations and 'flip_completed' not in cfg.terminations
    assert 'flip_failed' in cfg.terminations
    assert cfg.episode_length_s > cfg.commands['side_roll'].max_idle_s + 3
    for key in ('arc_pose', 'clean_finish', 'takeoff_arc'):
        assert cfg.rewards[key].weight == base.rewards[key].weight
    assert load_rl_cfg(task).actor.class_name.endswith(':ArcIdleActor')
    assert list(cfg.observations['actor'].terms)[-1] == 'side_roll'
