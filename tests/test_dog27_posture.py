"""CPU checks for the low-pose geometry and the explicit posture command contract."""

from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from src.tasks.velocity.config.dog27.locomotion.env_cfgs import dog27_flat_blind_env_cfg
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

import src.tasks  # noqa: F401 -- register project tasks
from src.assets.robots.dog27.dog27_constants import get_spec
from src.assets.robots.dog27.posture import (
    CLEARANCE_TARGET,
    CROUCH_ANGLES,
    CROUCH_BASE_HEIGHT,
    LEG_JOINT_NAMES,
)
from src.tasks.velocity.config.dog27.posture.mdp.posture import (
    PostureCommandCfg,
    PostureVelocityCommandCfg,
    clearance_penalty,
    zero_command_drift,
    zero_command_joint_motion,
    zero_command_mask,
    zero_command_pose,
)


def test_folded_geometry_fits_clearance_and_knee_limits():
    model = get_spec().compile()
    data = mujoco.MjData(model)
    data.qpos[2] = CROUCH_BASE_HEIGHT
    for name, angle in zip(LEG_JOINT_NAMES, CROUCH_ANGLES, strict=True):
        joint = model.joint(name).id
        assert model.jnt_range[joint, 0] <= angle <= model.jnt_range[joint, 1]
        if "calf" in name:
            assert np.abs(model.jnt_range[joint]).max() == 2.5
        data.qpos[model.jnt_qposadr[joint]] = angle
    mujoco.mj_forward(model, data)
    robot = SimpleNamespace(
        indexing=SimpleNamespace(geom_ids=torch.arange(model.ngeom))
    )
    env = SimpleNamespace(
        device="cpu",
        num_envs=1,
        sim=SimpleNamespace(
            mj_model=model,
            data=SimpleNamespace(
                geom_xpos=torch.tensor(data.geom_xpos)[None],
                geom_xmat=torch.tensor(data.geom_xmat)[None],
            ),
        ),
        scene={"robot": robot},
    )

    class Scene(dict):
        env_origins = torch.zeros(1, 3)

    env.scene = Scene(env.scene)
    measured = clearance_penalty(None, env).height(env).item()
    assert 0.270 < measured < CLEARANCE_TARGET
    # Front and rear knees fold inward. Leave space between their 49 mm hubs.
    for front, rear in (("FR", "RR"), ("FL", "RL")):
        front_knee = data.xpos[model.body(f"{front}_calf").id]
        rear_knee = data.xpos[model.body(f"{rear}_calf").id]
        assert np.linalg.norm(front_knee - rear_knee) > 2 * 0.049 + 0.001
    # All tilted wheels touch the same plane. Do not obtain clearance by
    # putting wheels below ground or ignoring their sidewall thickness.
    for leg in ("FR", "FL", "RR", "RL"):
        geom = model.geom(f"{leg}_wheel_collision").id
        row = data.geom_xmat[geom].reshape(3, 3)[2]
        size = model.geom_size[geom]
        extent = size[0] * np.linalg.norm(row[:2]) + size[1] * abs(row[2])
        assert abs(data.geom_xpos[geom, 2] - extent) < 1e-5


def test_posture_override_blending_and_scoped_reset():
    env = SimpleNamespace(num_envs=3, device="cpu")
    term = PostureCommandCfg(resampling_time_range=(5.0, 9.0)).build(env)
    ids = torch.arange(3)
    term.set_mode(1)
    term.reset(ids)
    term.compute(0.0)
    torch.testing.assert_close(term.command[:, 1], torch.zeros(3))
    term.compute(1.0)
    torch.testing.assert_close(term.command[:, 1], torch.full((3,), 0.5))
    before = term.command.clone()
    term.reset(torch.tensor([1]))
    term.compute(0.0, torch.tensor([1]))
    torch.testing.assert_close(term.command[[0, 2]], before[[0, 2]])
    assert term.command[1, 1] == 0.0
    term.compute(torch.tensor([1.0, 0.0, 1.0]))
    torch.testing.assert_close(term.command[:, 1], torch.tensor([1.0, 0.0, 1.0]))
    term.time_left[:] = 0.0
    term.compute(0.0)  # Resampling must not cancel a persistent manual mode.
    assert (term.command[:, 0] == 1.0).all()
    term.set_mode(0)
    term.compute(2.0)
    assert (term.command == 0.0).all()


def test_low_velocity_mask_applies_after_gui_override():
    posture = torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.5]])
    env = SimpleNamespace(
        num_envs=3,
        device="cpu",
        step_dt=0.02,
        scene={"robot": object()},
        command_manager=SimpleNamespace(get_command=lambda name: posture),
    )
    cfg = PostureVelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=(5.0, 9.0),
        heading_command=False,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 0.7),
            lin_vel_y=(-0.3, 0.3),
            ang_vel_z=(-0.8, 0.8),
        ),
    )
    term = cfg.build(env)
    term._update_metrics = lambda: None
    term.time_left[:] = 10.0
    term.vel_command_b[:] = torch.tensor([0.7, 0.3, 0.8])
    term._joystick_enabled = SimpleNamespace(value=True)
    term._joystick_get_env_idx = lambda: 0
    term._joystick_sliders = [SimpleNamespace(value=x) for x in (0.7, 0.3, 0.8)]
    term.compute(0.0)
    torch.testing.assert_close(term.command[0], torch.tensor([0.4, 0.0, 0.6]))
    torch.testing.assert_close(term.command[1], torch.tensor([0.7, 0.3, 0.8]))
    torch.testing.assert_close(term.command[2], torch.tensor([0.4, 0.0, 0.6]))


def test_new_task_does_not_change_existing_task_commands():
    low = load_env_cfg("Dog27-Flat-Posture")
    old = dog27_flat_blind_env_cfg()
    assert "posture" in low.commands and "posture" not in old.commands
    assert low.scene.terrain.terrain_type == "plane"
    assert low.scene.terrain.terrain_generator is None
    assert low.curriculum == {}
    assert "stand_still" not in low.rewards
    assert "stand_still" in old.rewards
    assert "zero_command_pose" in low.rewards
    assert "zero_command_pose" not in old.rewards


def test_zero_command_costs_cover_both_modes_and_release_during_transition():
    # Standing, crouching, lowering, rising, commanded motion, near-zero.
    posture = torch.tensor(
        [[0.0, 0.0], [1.0, 1.0], [1.0, 0.5], [0.0, 0.5], [0.0, 0.0], [1.0, 1.0]]
    )
    twist = torch.zeros(6, 3)
    twist[4, 0] = 0.2
    twist[5, 2] = 0.05
    reference = torch.tensor(
        [list(CROUCH_ANGLES) if mode else [0.0] * 12 for mode in posture[:, 0]]
    )
    robot_data = SimpleNamespace(
        joint_pos=reference.clone(),
        joint_vel=torch.ones(6, 16),
        root_link_lin_vel_b=torch.full((6, 3), 0.1),
        root_link_ang_vel_b=torch.full((6, 3), 0.1),
    )
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=robot_data)},
        extras={},
        command_manager=SimpleNamespace(
            get_command=lambda name: posture if name == "posture" else twist,
            get_term=lambda name: SimpleNamespace(reference=reference),
        ),
    )
    legs = SimpleNamespace(name="robot", joint_ids=slice(0, 12))
    wheels = SimpleNamespace(name="robot", joint_ids=slice(12, 16))
    expected = torch.tensor([True, True, False, False, False, True])
    torch.testing.assert_close(zero_command_mask(env), expected)
    assert (zero_command_pose(env, legs) == 0.0).all()
    robot_data.joint_pos += 0.2
    pose_cost = zero_command_pose(env, legs)
    drift_cost = zero_command_drift(env)
    for cost in (
        pose_cost,
        drift_cost,
        zero_command_joint_motion(env, legs),
        zero_command_joint_motion(env, wheels),
    ):
        assert (cost[expected] > 0.0).all()
        assert (cost[~expected] == 0.0).all()
    assert (drift_cost < 2.0).all()
    robot_data.joint_vel.zero_()
    robot_data.root_link_lin_vel_b.zero_()
    robot_data.root_link_ang_vel_b.zero_()
    assert (zero_command_drift(env) == 0.0).all()
    assert (zero_command_joint_motion(env, legs) == 0.0).all()
    assert (zero_command_joint_motion(env, wheels) == 0.0).all()


def test_still_tuning_scoped_to_posture_task():
    posture = load_env_cfg('Dog27-Flat-Posture')
    ordinary = dog27_flat_blind_env_cfg()
    assert posture.commands['twist'].rel_standing_envs == .35
    assert ordinary.commands['twist'].rel_standing_envs != .35
    assert posture.rewards['zero_command_leg_motion'].weight == -.02
    assert posture.rewards['zero_command_wheel_motion'].weight == -.04
    for name in ['zero_command_wheel_target', 'zero_command_action_rate']:
        assert name not in posture.rewards
        assert name not in ordinary.rewards
