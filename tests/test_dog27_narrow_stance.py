from types import SimpleNamespace as NS

import mujoco
import torch
from mjlab.tasks.registry import load_env_cfg

from src.assets.robots.dog27.dog27_constants import DOG27_LEG_JOINT_NAMES, get_spec
from src.tasks.velocity.config.dog27.locomotion.env_cfgs import dog27_flat_blind_env_cfg
from src.tasks.velocity.config.dog27.locomotion.mdp import wheel_geometry as b
from src.tasks.velocity.config.dog27.locomotion.mdp import zero_command
from src.tasks.velocity.config.dog27.narrow_velocity.mdp import (
    narrow_velocity as narrow,
)


def test_reference_tire_envelope():
    cfg = load_env_cfg("Dog27-Narrow-Velocity")
    model = get_spec().compile()
    data = mujoco.MjData(model)

    def width(task):
        q = task.scene.entities["robot"].init_state.joint_pos
        for name in DOG27_LEG_JOINT_NAMES:
            j = model.joint(name)
            data.qpos[j.qposadr[0]] = q[name]
        mujoco.mj_forward(model, data)
        lo = []
        hi = []
        for name in b.WHEELS:
            i = model.geom(name).id
            a = torch.tensor(data.geom_xmat[i].reshape(3, 3)[1, 2])
            e = b.cylinder_extent(a).item()
            lo.append(data.geom_xpos[i, 1] - e)
            hi.append(data.geom_xpos[i, 1] + e)
        return max(hi) - min(lo)

    assert 0.365 < width(cfg) < 0.37
    assert width(dog27_flat_blind_env_cfg()) > 0.43
    assert cfg.scene.entities["robot"].articulation.actuators[0].stiffness == 80


def test_substep_width_violation_latches_until_reset(monkeypatch):
    env = NS()
    span = torch.tensor([0.41])
    monkeypatch.setattr(b, "wheel_geometry", lambda _: (None, span))
    assert narrow.monitor_width(env).item() > 0.4
    span.fill_(0.37)
    assert narrow.width_failure(env).item()
    monkeypatch.setattr(narrow, "reset_root_state_uniform", lambda *a, **kw: None)
    monkeypatch.setattr(narrow, "step_mask", lambda _: torch.tensor([False]))
    narrow.reset_narrow(env, torch.tensor([0]), {}, {})
    assert not narrow.width_failure(env).item()
    assert env._narrow_width_peak.item() == 0.0


def test_zero_command_wheel_penalty_is_separate_and_turn_is_not_zero():
    qd = torch.zeros(1, 16)
    qd[:, 12:] = 10.0
    cmd = torch.zeros(1, 3)
    env = NS(
        scene={"robot": NS(data=NS(joint_vel=qd))},
        command_manager=NS(get_command=lambda _: cmd),
    )
    assert (
        zero_command.zero_command_joint_velocity(
            env, NS(joint_ids=list(range(12)))
        ).item()
        == 0.0
    )
    assert (
        zero_command.zero_command_joint_velocity(
            env, NS(joint_ids=list(range(12, 16)))
        ).item()
        == 100.0
    )
    cmd[:, 2] = 0.3
    assert (
        zero_command.zero_command_joint_velocity(
            env, NS(joint_ids=list(range(12, 16)))
        ).item()
        == 0.0
    )
