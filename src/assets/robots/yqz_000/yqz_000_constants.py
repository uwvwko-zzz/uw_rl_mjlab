"""YQZ-000 URDF adapter and hybrid position/velocity control (mjlab 1.6).

Pose, gains, scales and armature follow HIMLoco's YQZ000RoughCfg.
The bundled URDF supplies masses, inertias, collision shapes and joint limits.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

RESOURCE_DIR = Path(__file__).resolve().parent.parent / 'YQZ-000'
LEG_ORDER = ('FR', 'FL', 'RR', 'RL')
YQZ_LEG_JOINT_NAMES = tuple(
    f'{leg}_{joint}_joint' for leg in LEG_ORDER for joint in ('hip', 'thigh', 'calf')
)
YQZ_WHEEL_JOINT_NAMES = tuple(f'{leg}_foot_joint' for leg in LEG_ORDER)
DEFAULT_ANGLES = (-0.12, 0.8, -1.55, 0.12, -0.8, 1.55,
                  0.12, -0.8, 1.55, -0.12, 0.8, -1.55)


def get_spec() -> mujoco.MjSpec:
    """Load the portable source URDF and add a floating base and named geoms."""
    if not (RESOURCE_DIR / 'meshes_visual').is_dir():
        raise FileNotFoundError('Generate visual meshes on the server with scripts/prepare_yqz_meshes.py')
    source = ET.parse(RESOURCE_DIR / 'urdf/YQZ-000.urdf').getroot()
    for mesh in source.iter('mesh'):
        mesh.set('filename', Path(mesh.attrib['filename']).name)
    extension = ET.SubElement(source, 'mujoco')
    ET.SubElement(extension, 'compiler', meshdir=str(RESOURCE_DIR / 'meshes_visual'),
                  discardvisual='false', fusestatic='false')
    # The source uses +/-9999 for wheels; make their continuous nature explicit.
    for joint in source.findall('joint'):
        if joint.attrib['name'] in YQZ_WHEEL_JOINT_NAMES:
            joint.set('type', 'continuous')
    spec = mujoco.MjSpec.from_string(ET.tostring(source, encoding='unicode'))
    base = spec.body('base_link')
    base.add_freejoint(name='floating_base')
    for body in spec.bodies:
        for index, geom in enumerate(body.geoms):
            if geom.contype:
                if body.name.endswith('_foot_Link'):
                    geom.name = body.name[:2] + '_wheel_collision'
                else:
                    geom.name = f'{body.name}_collision'
                geom.group = 3
                geom.contype, geom.conaffinity = 1, 0
                geom.friction[:] = (1.0, 0.005, 0.0001)
            else:
                geom.name = f'{body.name}_visual_{index}'
                geom.group = 2
    return spec


def get_yqz_000_robot_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.50),
            joint_pos={**dict(zip(YQZ_LEG_JOINT_NAMES, DEFAULT_ANGLES)),
                       **dict.fromkeys(YQZ_WHEEL_JOINT_NAMES, 0.0)},
            joint_vel={'.*': 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                BuiltinPositionActuatorCfg(
                    target_names_expr=(r'.*_(hip|thigh)_joint',),
                    stiffness=80.0, damping=2.0, effort_limit=60.0, armature=0.01,
                ),
                BuiltinPositionActuatorCfg(
                    target_names_expr=(r'.*_calf_joint',),
                    stiffness=80.0, damping=2.0, effort_limit=120.0, armature=0.01,
                ),
                BuiltinVelocityActuatorCfg(
                    target_names_expr=YQZ_WHEEL_JOINT_NAMES,
                    damping=0.5, effort_limit=17.0, armature=0.01,
                ),
            ),
            soft_joint_pos_limit_factor=0.9,
        ),
        collisions=(CollisionCfg(
            geom_names_expr=('.*_collision',), contype=1, conaffinity=0,
            condim=3, priority=1,
        ),),
    )
