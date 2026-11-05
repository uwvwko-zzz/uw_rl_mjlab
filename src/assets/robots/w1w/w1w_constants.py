"""W1W articulation in the original URDF joint coordinates."""

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg, XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from . import parameters as robot


def get_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(robot.ROBOT_XML))


def get_w1w_robot_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, robot.SPAWN_HEIGHT),
            joint_pos={**dict(zip(robot.LEG_JOINTS, robot.DEFAULT_Q)),
                       **dict.fromkeys(robot.WHEEL_JOINTS, 0.0)},
            joint_vel={".*": 0.0},
        ),
        collisions=(CollisionCfg(
            geom_names_expr=(".*_collision",), contype=1, conaffinity=0,
            condim=3, priority=0, margin=0.0,
        ),),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=(
                BuiltinPositionActuatorCfg(
                    target_names_expr=tuple(f"{leg}_{part}_joint" for leg in robot.LEGS for part in ("hip", "thigh")),
                    stiffness=80.0, damping=2.0, effort_limit=120.0, armature=0.01,
                ),
                BuiltinPositionActuatorCfg(
                    target_names_expr=tuple(f"{leg}_calf_joint" for leg in robot.LEGS),
                    stiffness=80.0, damping=2.0, effort_limit=175.38, armature=0.02,
                ),
                XmlActuatorCfg(target_names_expr=robot.WHEEL_JOINTS),
            ),
            soft_joint_pos_limit_factor=0.9,
        ),
    )
