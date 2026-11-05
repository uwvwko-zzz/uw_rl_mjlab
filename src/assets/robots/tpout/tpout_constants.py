"""Unitree TPOUT constants."""

from pathlib import Path

import mujoco

from src import SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg, XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

TPOUT_XML: Path = (
  SRC_PATH / "assets" / "robots" / "tpout" / "xmls" / "tpout.xml"
)

# Requested action/joint order (matches Unitree SDK command order).
TPOUT_LEG_JOINT_NAMES: tuple[str, ...] = (
  "FR_hip_joint",
  "FR_thigh_joint",
  "FR_calf_joint",
  "FL_hip_joint",
  "FL_thigh_joint",
  "FL_calf_joint",
  "RR_hip_joint",
  "RR_thigh_joint",
  "RR_calf_joint",
  "RL_hip_joint",
  "RL_thigh_joint",
  "RL_calf_joint",
)
TPOUT_WHEEL_JOINT_NAMES: tuple[str, ...] = (
  "FR_foot_joint",
  "FL_foot_joint",
  "RR_foot_joint",
  "RL_foot_joint",
)
TPOUT_ALL_JOINT_NAMES: tuple[str, ...] = TPOUT_LEG_JOINT_NAMES + TPOUT_WHEEL_JOINT_NAMES

TPOUT_HIP_JOINT_NAMES: tuple[str, ...] = (
  "FR_hip_joint",
  "FL_hip_joint",
  "RR_hip_joint",
  "RL_hip_joint",
)
TPOUT_THIGH_JOINT_NAMES: tuple[str, ...] = (
  "FR_thigh_joint",
  "FL_thigh_joint",
  "RR_thigh_joint",
  "RL_thigh_joint",
)
TPOUT_CALF_JOINT_NAMES: tuple[str, ...] = (
  "FR_calf_joint",
  "FL_calf_joint",
  "RR_calf_joint",
  "RL_calf_joint",
)

TPOUT_LEG_JOINT_REGEX: str = r"^(FR|FL|RR|RL)_(hip|thigh|calf)_joint$"
TPOUT_WHEEL_JOINT_REGEX: str = r"^(FR|FL|RR|RL)_(foot|wheel)_joint$"


def get_spec() -> mujoco.MjSpec:
  if not TPOUT_XML.exists():
    raise FileNotFoundError(
      f"TPOUT MJCF not found at {TPOUT_XML}. "
      "Place your converted tpout.xml and meshes under this package."
    )
  spec = mujoco.MjSpec.from_file(str(TPOUT_XML))
  return spec


def get_stairs_spec() -> mujoco.MjSpec:
  """Keep the pre-reset model clear of terrain during buffer allocation."""
  spec = get_spec()
  # MuJoCo allocates from qpos0 before mjlab applies the episode keyframe.
  # The XML's zero-height free base intersects terrain at that point. Moving
  # only this bootstrap pose avoids inflated contact buffers; INIT_STATE and
  # the episode reset pose remain unchanged.
  spec.body("base_link").pos[:] = (0.0, 0.0, 3.0)
  return spec


##
# Actuator config.
##

TPOUT_ACTUATOR_HIP = BuiltinPositionActuatorCfg(
  target_names_expr=TPOUT_HIP_JOINT_NAMES,
  stiffness=80.0,
  damping=2.0,
  effort_limit=180.0,
  armature=0.01,
)
TPOUT_ACTUATOR_THIGH = BuiltinPositionActuatorCfg(
  target_names_expr=TPOUT_THIGH_JOINT_NAMES,
  stiffness=80.0,
  damping=2.0,
  effort_limit=180.0,
  armature=0.01,
)
TPOUT_ACTUATOR_CALF = BuiltinPositionActuatorCfg(
  target_names_expr=TPOUT_CALF_JOINT_NAMES,
  stiffness=80.0,
  damping=2.0,
  effort_limit=180.0,
  armature=0.02,
)
TPOUT_ACTUATOR_WHEEL = XmlActuatorCfg(
  target_names_expr=TPOUT_WHEEL_JOINT_NAMES,
)

##
# Keyframes.
##


INIT_STATE = EntityCfg.InitialStateCfg(pos=(0,0,0.49016590622528594), joint_pos={'FR_hip_joint': -0.1, 'FR_thigh_joint': 0.9, 'FR_calf_joint': 1.8, 'FR_foot_joint': 0.0, 'FL_hip_joint': 0.1, 'FL_thigh_joint': -0.9, 'FL_calf_joint': -1.8, 'FL_foot_joint': 0.0, 'RR_hip_joint': 0.1, 'RR_thigh_joint': 0.9, 'RR_calf_joint': 1.8, 'RR_foot_joint': 0.0, 'RL_hip_joint': -0.1, 'RL_thigh_joint': -0.9, 'RL_calf_joint': -1.8, 'RL_foot_joint': 0.0}, joint_vel={".*":0.0})

##
# Collision config.
##

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=0,
  condim={r".*_foot_Link_0_collision": 3, ".*": 1},
  priority={r".*_foot_Link_0_collision": 1, ".*": 0},
)

##
# Final config.
##

TPOUT_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    TPOUT_ACTUATOR_HIP,
    TPOUT_ACTUATOR_THIGH,
    TPOUT_ACTUATOR_CALF,
    TPOUT_ACTUATOR_WHEEL,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_tpout_robot_cfg() -> EntityCfg:
  """Get a fresh TPOUT robot configuration instance."""
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=TPOUT_ARTICULATION,
  )
