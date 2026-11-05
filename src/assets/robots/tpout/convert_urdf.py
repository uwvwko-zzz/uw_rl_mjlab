"""Convert native TPOUT URDF without changing physical axes or inertias."""
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np,mujoco,trimesh,shutil
from scipy.spatial.transform import Rotation
a=Path(__file__).resolve().parent;u=E.parse(a/'urdf/tpout_native.urdf').getroot()
m=E.Element('mujoco',model='tpout');E.SubElement(m,'compiler',angle='radian',meshdir='../meshes',autolimits='true');assets=E.SubElement(m,'asset');world=E.SubElement(m,'worldbody');act=E.SubElement(m,'actuator')
links={x.get('name'):x for x in u.findall('link')};children={}
for j in u.findall('joint'):children.setdefault(j.find('parent').get('link'),[]).append(j)
def frame(out,orig):
 if orig is None:return
 out.set('pos',orig.get('xyz','0 0 0'));q=Rotation.from_euler('xyz',np.fromstring(orig.get('rpy','0 0 0'),sep=' ')).as_quat();out.set('quat',' '.join(map(str,[q[3],*q[:3]])))
def build(name,parent,j=None):
 b=E.SubElement(parent,'body',name=name)
 if j is None:E.SubElement(b,'freejoint',name='floating_base_joint')
 else:
  frame(b,j.find('origin'));kw=dict(name=j.get('name'),type='hinge',axis=j.find('axis').get('xyz'))
  if 'foot' not in j.get('name'):kw['range']=j.find('limit').get('lower')+' '+j.find('limit').get('upper')
  else:kw['limited']='false'
  E.SubElement(b,'joint',**kw)
  if 'foot' in j.get('name'):E.SubElement(act,'velocity',name=j.get('name'),joint=j.get('name'),kv='1.5',forcelimited='true',forcerange='-28.68 28.68')
 l=links[name];inert=l.find('inertial');i=E.SubElement(b,'inertial',mass=inert.find('mass').get('value'),fullinertia=' '.join(inert.find('inertia').get(k) for k in ['ixx','iyy','izz','ixy','ixz','iyz']));i.set('pos',inert.find('origin').get('xyz')); assert np.allclose(np.fromstring(inert.find('origin').get('rpy','0 0 0'),sep=' '),0)
 for typ in ['visual','collision']:
  for idx,item in enumerate(l.findall(typ)):
   geom=item.find('geometry');shape=list(geom)[0];attrs=dict(name=f'{name}_{idx}_{typ}',density='0',group='2' if typ=='visual' else '3',contype='0' if typ=='visual' else '1',conaffinity='0' if typ=='visual' else '0')
   if shape.tag=='mesh':
    f=Path(shape.get('filename')).name;out=a/'meshes'/Path(f).with_suffix('.obj')
    if not out.exists():trimesh.load(a/'meshes'/f,force='mesh').export(out)
    mesh=f'{name}_{typ}_{idx}';E.SubElement(assets,'mesh',name=mesh,file=out.name);attrs.update(type='mesh',mesh=mesh)
   elif shape.tag=='box':attrs.update(type='box',size=' '.join(map(str,np.fromstring(shape.get('size'),sep=' ')/2)))
   elif shape.tag=='cylinder':attrs.update(type='cylinder',size=f"{shape.get('radius')} {float(shape.get('length'))/2}")
   elif shape.tag=='sphere':attrs.update(type='sphere',size=shape.get('radius'))
   else:raise ValueError(shape.tag)
   g=E.SubElement(b,'geom',**attrs);frame(g,item.find('origin'))
 for child in children.get(name,[]):build(child.find('child').get('link'),b,child)
build('base_link',world);(a/'xmls').mkdir(exist_ok=True);E.indent(m);E.ElementTree(m).write(a/'xmls/tpout.xml',encoding='utf-8',xml_declaration=True)
