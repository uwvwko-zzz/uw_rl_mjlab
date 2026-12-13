"""Geometry for offline Go2 reference conversion only."""
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from src.assets.robots.dog27.dog27_constants import DOG27_LEG_JOINT_NAMES, get_spec

MOTION_DIR = Path(__file__).resolve().parents[2] / 'src/assets/robots/dog27/motions'
REFERENCE_FILE = MOTION_DIR / 'dog27_go2w_backflip.npz'
CALF_TORQUE_LIMIT = 33.
GO2_STAND = (.0, .8, -1.5)


def backflip_robot_spec():
    spec = get_spec()
    # MuJoCo clamps total joint actuator torque after the DC motor model.
    # Override the URDF's 17 N·m cap for these four joints in this task.
    for leg in ('FR', 'FL', 'RR', 'RL'):
        spec.joint(f'{leg}_calf_joint').actfrcrange[:] = (-CALF_TORQUE_LIMIT, CALF_TORQUE_LIMIT)
    return spec


def go2w_backflip_robot_spec():
    spec = backflip_robot_spec()
    for side in ('L', 'R'):
        for part in ('thigh', 'calf'):
            joint = spec.joint(f'R{side}_{part}_joint')
            # The corresponding front/rear pitch axes already agree per side.
            # Mirror the physical bend range so the rear knees can fold rearward.
            lo, hi = joint.range.copy()
            joint.range[:] = (-hi, -lo)
    return spec


@lru_cache(maxsize=1)
def go2_joint_signs():
    spec = go2w_backflip_robot_spec()
    return tuple(float(spec.joint(name).axis[0 if '_hip_' in name else 1])
                 for name in DOG27_LEG_JOINT_NAMES)


def go2w_backflip_default_angles():
    return dict(zip(DOG27_LEG_JOINT_NAMES, (q * sign for q, sign in zip(
        GO2_STAND * 4, go2_joint_signs(), strict=True,
    )), strict=True))


@lru_cache(maxsize=1)
def go2w_backflip_standing_height():
    model = go2w_backflip_robot_spec().compile()
    data = mujoco.MjData(model)
    for name, value in go2w_backflip_default_angles().items():
        data.joint(name).qpos[:] = value
    mujoco.mj_forward(model, data)
    return -.001 - min(wheel_bottom_heights(model, data))


def wheel_bottom_heights(model, data):
    values = []
    for leg in ('FL', 'FR', 'RL', 'RR'):
        geom = model.geom(f'{leg}_wheel_collision').id
        axis_z = abs(float(data.geom_xmat[geom, 8]))
        radius, half_width = model.geom_size[geom, :2]
        vertical_extent = radius * np.sqrt(max(0., 1. - axis_z**2)) + half_width * axis_z
        values.append(float(data.geom_xpos[geom, 2] - vertical_extent))
    return values
