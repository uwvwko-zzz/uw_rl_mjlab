"""CPU MuJoCo model construction matching the server AllTest6 validation."""
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'src/assets/robots/all_test6'
XML = ASSETS / 'xmls/humanoid.xml'
SIMPLIFIED_XML = ASSETS / 'xmls/humanoid_simplified.xml'

def make_model(mode, cache, ground_name='map_flat_ground'):
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(SIMPLIFIED_XML if mode == 'simplified' else XML)
    root = tree.getroot(); assets = root.find('asset')
    root.find('compiler').set('meshdir', str(cache.resolve()))
    for mesh in list(assets):
        if mesh.tag != 'mesh': continue
        name = mesh.get('name'); stem = name.removesuffix('_mesh')
        mesh.set('file', str((ASSETS/'meshes_simplified'/f'{stem}.stl').resolve()))
        if mode == 'original':
            hull = cache / f'{stem}_hull.stl'
            if not hull.exists():
                import trimesh
                trimesh.load(ASSETS/'meshes'/f'{stem}.obj', force='mesh').convex_hull.export(hull)
            ET.SubElement(assets, 'mesh', name=name+'_hull', file=str(hull.resolve()))
            root.find(f".//geom[@name='{stem}_collision']").set('mesh', name+'_hull')
    ET.SubElement(assets,'texture',name='floor_texture',type='2d',builtin='checker',width='512',height='512',rgb1='.18 .25 .32',rgb2='.35 .42 .48')
    ET.SubElement(assets,'material',name='floor_material',texture='floor_texture',texrepeat='2 2',texuniform='true')
    actuator = root.find('actuator')
    if actuator is None: actuator=ET.SubElement(root,'actuator')
    # Match the server's URDF joint effort limits and initial PD values.
    urdf=ET.parse(ASSETS/'urdf/humanoid.urdf').getroot()
    limits={j.get('name'):j.find('limit').get('effort') for j in urdf.findall('joint') if j.get('type')!='fixed'}
    for joint in root.findall('.//worldbody//joint'):
        name=joint.get('name')
        kp,kd=(100,4) if any(x in name for x in ('hip','knee','ankle')) else (60,3)
        joint.set('armature','0.01')
        ET.SubElement(actuator,'position',name=name+'_motor',joint=name,kp=str(kp),kv=str(kd),forcelimited='true',forcerange=f'-{limits[name]} {limits[name]}',ctrllimited='false')
    spec=mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'))
    for side in ('left','right'):
        spec.add_exclude(name=side+'_shin_foot',bodyname1=side+'_knee_link',bodyname2=side+'_ankle_roll_link')
    for geom in spec.geoms:
        if geom.name.endswith('_collision'):
            geom.condim=3; geom.priority=1; geom.friction=[.8,.005,.0001]
    spec.worldbody.add_geom(name=ground_name,type=mujoco.mjtGeom.mjGEOM_PLANE,size=[50,50,.1],material='floor_material',friction=[.8,.005,.0001])
    spec.worldbody.add_light(type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,pos=[0,-3,4],dir=[0,1,-1],ambient=[.3,.3,.3],diffuse=[.8,.8,.8])
    model=spec.compile(); model.opt.timestep=.005
    model.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if hasattr(mujoco.mjtEnableBit, 'mjENBL_MULTICCD'):
        model.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    elif hasattr(mujoco.mjtDisableBit, 'mjDSBL_MULTICCD'):
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    model.opt.iterations=10; model.opt.ls_iterations=20; model.opt.ccd_iterations=50
    model.vis.global_.offwidth=960; model.vis.global_.offheight=720
    return model
