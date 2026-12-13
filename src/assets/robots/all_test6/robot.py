"""All-test6 demo robot. PD gains are initial simulation tuning values."""
from pathlib import Path
import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg
XML = Path(__file__).parent / "xmls/humanoid.xml"
SIMPLIFIED_XML = XML.with_name("humanoid_simplified.xml")
def get_spec(xml=XML):
    spec = mujoco.MjSpec.from_file(str(xml))
    # The source shin/foot convex hulls overlap across the two ankle joints
    # (~22 mm at the default pose). They are mechanically adjacent, despite
    # the intervening ankle-pitch body. Do not generate internal contact forces
    # between these housings; retain ground and other self-collisions.
    for side in ("left", "right"):
        spec.add_exclude(
            name=f"{side}_shin_foot",
            bodyname1=f"{side}_knee_link",
            bodyname2=f"{side}_ankle_roll_link",
        )
    return spec
def get_simplified_spec():
    return get_spec(SIMPLIFIED_XML)

def get_simplified_robot_cfg():
    cfg = get_robot_cfg()
    cfg.spec_fn = get_simplified_spec
    return cfg

def get_robot_cfg():
    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(0,0,0.7870395850843719), joint_pos={".*": 0.0, ".*_hip_pitch_joint": -0.15, ".*_knee_joint": 0.3, ".*_ankle_pitch_joint": -0.15}, joint_vel={".*":0.0}),
        articulation=EntityArticulationInfoCfg(actuators=(
            BuiltinPositionActuatorCfg(target_names_expr=("left_hip_pitch_joint",), stiffness=100.0, damping=4.0, effort_limit=120.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("left_hip_roll_joint",), stiffness=100.0, damping=4.0, effort_limit=120.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("left_hip_yaw_joint",), stiffness=100.0, damping=4.0, effort_limit=60.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("left_knee_joint",), stiffness=100.0, damping=4.0, effort_limit=60.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("left_ankle_pitch_joint",), stiffness=100.0, damping=4.0, effort_limit=96.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("left_ankle_roll_joint",), stiffness=100.0, damping=4.0, effort_limit=82.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("right_hip_pitch_joint",), stiffness=100.0, damping=4.0, effort_limit=120.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("right_hip_roll_joint",), stiffness=100.0, damping=4.0, effort_limit=120.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("right_hip_yaw_joint",), stiffness=100.0, damping=4.0, effort_limit=60.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("right_knee_joint",), stiffness=100.0, damping=4.0, effort_limit=60.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("right_ankle_pitch_joint",), stiffness=100.0, damping=4.0, effort_limit=96.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("right_ankle_roll_joint",), stiffness=100.0, damping=4.0, effort_limit=82.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("waist_yaw_joint",), stiffness=60.0, damping=3.0, effort_limit=120.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("waist_roll_joint",), stiffness=60.0, damping=3.0, effort_limit=72.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("waist_pitch_joint",), stiffness=60.0, damping=3.0, effort_limit=62.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("left_shoulder_pitch_joint",), stiffness=60.0, damping=3.0, effort_limit=42.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("left_shoulder_roll_joint",), stiffness=60.0, damping=3.0, effort_limit=42.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("left_shoulder_yaw_joint",), stiffness=60.0, damping=3.0, effort_limit=42.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("left_elbow_joint",), stiffness=60.0, damping=3.0, effort_limit=42.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("left_wrist_roll_joint",), stiffness=60.0, damping=3.0, effort_limit=42.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("left_wrist_pitch_joint",), stiffness=60.0, damping=3.0, effort_limit=42.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("left_wrist_yaw_joint",), stiffness=60.0, damping=3.0, effort_limit=42.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("right_shoulder_pitch_joint",), stiffness=60.0, damping=3.0, effort_limit=42.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("right_shoulder_roll_joint",), stiffness=60.0, damping=3.0, effort_limit=42.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("right_shoulder_yaw_joint",), stiffness=60.0, damping=3.0, effort_limit=42.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("right_elbow_joint",), stiffness=60.0, damping=3.0, effort_limit=42.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("right_wrist_roll_joint",), stiffness=60.0, damping=3.0, effort_limit=42.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("right_wrist_pitch_joint",), stiffness=60.0, damping=3.0, effort_limit=42.0, armature=0.01),
            BuiltinPositionActuatorCfg(target_names_expr=("right_wrist_yaw_joint",), stiffness=60.0, damping=3.0, effort_limit=42.0, armature=0.01),
        ), soft_joint_pos_limit_factor=0.9),
        collisions=(CollisionCfg(geom_names_expr=(".*_collision",), contype=1, conaffinity=1, condim=3, priority=1, friction=(0.8,)),),
    )
