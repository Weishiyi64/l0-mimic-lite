"""Synchronize URDF mass properties and effort limits into the existing MJCF.
Preserves scene settings, geometries, joint order and collision exclusions.
Dependencies: numpy, scipy, mujoco. Run tools/check_conversion.py after this script.
"""
from pathlib import Path
import re
import argparse
import sys
import numpy as np
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET
from check_conversion import urdf_inertia, urdf_pose

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from l0_constants import MOTOR_SPECS, JOINT_MOTORS
def fmt(value):
    text = format(float(value), '.8f').rstrip('0').rstrip('.')
    return '0' if text == '-0' else text

parser=argparse.ArgumentParser()
parser.add_argument('--urdf',type=Path,default=ROOT/'urdf/l0.urdf')
parser.add_argument('--xml',type=Path,default=ROOT/'mjcf/l0.xml')
args=parser.parse_args()
# Standard URDF has effort/velocity limits, but no armature field.
urdf_old=args.urdf.read_bytes(); urdf_text=urdf_old.decode()
def update_urdf_joint(match):
    block=match.group(0); name=match.group(1)
    if name not in JOINT_MOTORS: return block
    spec=MOTOR_SPECS[JOINT_MOTORS[name]]
    def limit_update(m):
        e=ET.fromstring(m.group());e.set('effort',fmt(spec['effort']))
        e.set('velocity',fmt(spec['velocity']))
        return ET.tostring(e,encoding='unicode')
    block,n=re.subn(r'<limit\b[^>]*/>',limit_update,block);assert n==1,name
    return block
urdf_text=re.sub(r'<joint name="([^"]+)"[^>]*>.*?</joint>',update_urdf_joint,urdf_text,flags=re.S)
assert args.urdf.read_bytes()==urdf_old;args.urdf.write_bytes(urdf_text.encode())
u=ET.fromstring(urdf_text)
p=args.xml;old=p.read_bytes();text=old.decode()
for link in u.findall('link'):
    it=link.find('inertial')
    if it is None:continue
    tensor=urdf_inertia(it)
    eigenvalues, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0: axes[:, 0] *= -1
    quat = Rotation.from_matrix(axes).as_quat()[[3, 0, 1, 2]]
    new=ET.Element('inertial',pos=' '.join(fmt(v) for v in urdf_pose(it)[:3,3]),
                   mass=it.find('mass').get('value'),
                   diaginertia=' '.join(fmt(v) for v in eigenvalues),
                   quat=' '.join(fmt(v) for v in quat))
    pattern=r'(<body\b[^>]*\bname="'+re.escape(link.get('name'))+r'"[^>]*>(?:(?!<body\b).)*?)<inertial\b[^>]*/>'
    text,n=re.subn(pattern,lambda m:m.group(1)+ET.tostring(new,encoding='unicode'),text,flags=re.S)
    assert n==1,link.get('name')
for joint in u.findall("joint[@type='revolute']"):
    name=joint.get('name');effort=float(joint.find('limit').get('effort'));limit=f'{fmt(-effort)} {fmt(effort)}'
    pattern=r'<motor\b(?=[^>]*\bjoint="'+re.escape(name)+r'")[^>]*/>'
    def update(m):
        e=ET.fromstring(m.group());e.set('gear','1');e.set('forcelimited','true');e.set('forcerange',limit)
        e.set('ctrllimited','true');e.set('ctrlrange',limit)
        return ET.tostring(e,encoding='unicode')
    text,n=re.subn(pattern,update,text);assert n==1,name
# MuJoCo directly supports armature. Velocity caps are named custom data for
# the controller; adding metadata does not enforce a joint speed constraint.
for joint in u.findall("joint[@type='revolute']"):
    name=joint.get('name');spec=MOTOR_SPECS[JOINT_MOTORS[name]]
    pattern=r'<joint\b(?=[^>]*\bname="'+re.escape(name)+r'")[^>]*/>'
    def update_joint(m):
        e=ET.fromstring(m.group());e.set('armature',fmt(spec['armature']))
        return ET.tostring(e,encoding='unicode')
    text,n=re.subn(pattern,update_joint,text);assert n==1,name
custom=ET.fromstring(text).find('custom')
if custom is None:custom=ET.Element('custom')
for joint in u.findall("joint[@type='revolute']"):
    name=joint.get('name');key='velocity_limit_'+name
    element=custom.find(f"numeric[@name='{key}']")
    if element is None:element=ET.SubElement(custom,'numeric',name=key)
    element.set('data',fmt(MOTOR_SPECS[JOINT_MOTORS[name]]['velocity']))
ET.indent(custom,space='  ',level=1)
custom_text='  '+ET.tostring(custom,encoding='unicode').strip()+'\n'
if ET.fromstring(text).find('custom') is not None:
    text=re.sub(r'  <custom>.*?</custom>\n?',lambda m:custom_text,text,flags=re.S)
else:text=text.replace('</mujoco>',custom_text+'</mujoco>')
# The inherited visual material name was undefined. This default is currently
# overridden by explicit materials; make it valid for future visual additions.
text=text.replace('material="visualgeom"','material="default_material"')
ET.fromstring(text);assert p.read_bytes()==old;p.write_bytes(text.encode())
print('Synchronized full inertias, 21 joint motor limits and armatures; MJCF velocity caps stored as controller metadata.')
