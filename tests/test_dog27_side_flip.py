"""Regression tests for the airborne turn and first-contact success rules."""

import math
from types import SimpleNamespace

import pytest
import torch

from src.tasks.velocity.config.dog27.side_flip.side_flip_env_cfg import (
    FLIGHT,
    LAND,
    SideFlipCommandCfg,
)


@pytest.mark.parametrize('axis, direction', [(0, 1), (1, -1)])
def test_only_airborne_rotation_counts_and_first_contact_freezes_it(axis, direction):
    size = 3
    robot = SimpleNamespace(
        projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(size, 1),
        root_link_ang_vel_b=torch.zeros(size, 3),
        root_link_lin_vel_w=torch.zeros(size, 3),
        body_com_lin_vel_w=torch.zeros(size, 2, 3),
        model=SimpleNamespace(body_mass=torch.tensor([[1., 3.]]).repeat(size, 1)),
        indexing=SimpleNamespace(body_ids=[0, 1]),
        root_link_pos_w=torch.tensor([[0., 0., 0.477]]).repeat(size, 1),
        joint_pos=torch.zeros(size, 12),
        default_joint_pos=torch.zeros(size, 12),
        joint_vel=torch.zeros(size, 16),
    )
    wheel = SimpleNamespace(found=torch.ones(size, 4, 1), force_history=torch.zeros(size, 4, 1, 3))
    body = SimpleNamespace(found=torch.zeros(size, 1, 1), force_history=torch.zeros(size, 1, 1, 3))
    scene = type("Scene", (dict,), {"env_origins": torch.zeros(size, 3)})(
        robot=SimpleNamespace(data=robot),
        wheel_ground_contact=SimpleNamespace(data=wheel),
        nonwheel_ground_touch=SimpleNamespace(data=body),
    )
    env = SimpleNamespace(
        num_envs=size, device="cpu", scene=scene, step_dt=0.02,
        common_step_counter=0, episode_length_buf=torch.zeros(size, dtype=torch.long),
        action_manager=SimpleNamespace(action=torch.zeros(size, 12)),
    )
    term = SideFlipCommandCfg(
        automatic=False, resampling_time_range=(5., 5.),
        rotation_axis=axis, rotation_direction=direction,
    ).build(env)
    term.trigger(torch.arange(size))
    legs = SimpleNamespace(joint_ids=list(range(12)))
    wheels = SimpleNamespace(joint_ids=list(range(12, 16)))

    def step(angles):
        angles = torch.tensor(angles)
        robot.projected_gravity_b[:, 1 - axis] = -angles.sin()
        robot.projected_gravity_b[:, 2] = -angles.cos()
        env.common_step_counter += 1
        env.episode_length_buf += 1
        terms = term.sample(legs, wheels)
        assert term.sample(legs, wheels) is terms
        return terms

    step([0., 0., 0.])
    wheel.found[:2] = 0.
    robot.root_link_lin_vel_w[:2, 2] = 2.
    robot.body_com_lin_vel_w[:2, 0, 2] = 1.
    robot.body_com_lin_vel_w[:2, 1, 2] = 0.6
    robot.root_link_ang_vel_b[0, axis] = direction * 10.
    terms = step([0., 0., 0.])
    assert term.phase[:2].tolist() == [FLIGHT, FLIGHT]
    assert terms['launch_lift'][0] > 0.
    assert terms['launch_quality'][0] > 0.
    assert terms['launch_quality'][1] == 0.
    torch.testing.assert_close(term.launch_speed[:2], torch.full((2,), 0.7))
    torch.testing.assert_close(term.launch_root_speed[:2], torch.full((2,), 2.))
    robot.root_link_lin_vel_w.zero_()
    robot.root_link_ang_vel_b.zero_()
    robot.body_com_lin_vel_w.zero_()
    for index in range(1, 21):
        terms = step([math.tau * index / 21, index / 20, math.tau * index / 21])
        assert terms['useful_airtime'][0] > 0.
        assert terms['useful_airtime'][2] == 0.
    wheel.found.fill_(1.)
    terms = step([math.tau, 1.1, math.tau])
    assert not terms['useful_airtime'].any()

    assert term.phase[0] == LAND
    assert math.isclose(term.landing_turn[0].item(), math.tau, abs_tol=1e-5)
    assert terms["failed"].tolist() == [False, True, False]
    assert term.rotation[2] == 0.
    assert not terms["completed"].any()
    for _ in range(10):
        terms = step([math.tau - 0.05, 1.1, math.tau])
    assert math.isclose(term.rotation[0].item(), math.tau, abs_tol=1e-5)
    assert terms["standing_success"].tolist() == [1., 0., 0.]

    term.reset(torch.tensor([1]))
    assert not term.failed[1]
    assert term.completed[0]

    # An idle policy can choose corrections, but moving its targets away
    # from the default incurs a cost and a fall ends the idle episode.
    env.action_manager.action[1] = 0.5
    body.found[1] = 1.
    terms = step([math.tau, 1.1, math.tau])
    assert terms["idle_action"].tolist() == [0., 0.25, 0.]
    assert terms["failed"][1]
