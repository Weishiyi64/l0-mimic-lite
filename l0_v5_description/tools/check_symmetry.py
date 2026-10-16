"""Check left/right physical-plane symmetry in both URDF/MJCF variants."""
from pathlib import Path
import sys,json,math
import numpy as np
import mujoco
P=Path(__file__).resolve().parents[1];sys.path[:0]=[str(P),str(P/'tools')]
from check_conversion import urdf_pose,urdf_inertia
import xml.etree.ElementTree as E
S=np.diag([1.,-1.,1.]);all_results={}
for name in ['l0','l0_auto_charge']:
 root=E.parse(P/'urdf'/f'{name}.urdf').getroot();L={l.get('name'):l for l in root.findall('link')};J={j.get('name'):j for j in root.findall("joint[@type='revolute']")}
 m=mujoco.MjModel.from_xml_path(str(P/'mjcf'/f'{name}.xml'));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
 normal=urdf_pose(J['neck_yaw_joint'])[:3,:3][:,1];H=np.eye(3)-2*np.outer(normal,normal)
 center=(d.xpos[m.body('left_hip_pitch_link').id]+d.xpos[m.body('right_hip_pitch_link').id])/2
 pairs=[]
 for ln,l in L.items():
  if not ln.startswith('left_'):continue
  rn=ln.replace('left_','right_',1);a=l.find('inertial');b=L[rn].find('inertial');ia=urdf_inertia(a);ib=urdf_inertia(b)
  pair={'link':ln.removeprefix('left_'),'mass_difference_g':abs(float(a.find('mass').get('value'))-float(b.find('mass').get('value')))*1000,
        'local_com_mirror_error_mm':float(np.linalg.norm(urdf_pose(b)[:3,3]-S@urdf_pose(a)[:3,3])*1000),
        'inertia_mirror_relative_percent':float(np.linalg.norm(ib-S@ia@S)/np.linalg.norm(ia)*100)}
  pairs.append(pair)
 rng=np.random.default_rng(42);max_pos=0.;max_rot=0.
 for sample in range(17):
  mujoco.mj_resetData(m,d)
  for jn,j in J.items():
   if not jn.startswith('left_'):continue
   rjn=jn.replace('left_','right_',1);axis=np.fromstring(j.find('axis').get('xyz'),sep=' ');sign=1 if axis[1] else -1
   lim=j.find('limit');q=0. if sample==0 else rng.uniform(float(lim.get('lower')),float(lim.get('upper')))
   d.qpos[m.jnt_qposadr[m.joint(jn).id]]=q;d.qpos[m.jnt_qposadr[m.joint(rjn).id]]=sign*q
   la=m.joint(jn).id;ra=m.joint(rjn).id
   assert m.dof_armature[m.jnt_dofadr[la]]==m.dof_armature[m.jnt_dofadr[ra]]
   expected=np.array([float(lim.get('lower')),float(lim.get('upper'))]);expected=expected if sign==1 else -expected[::-1]
   assert np.allclose(m.jnt_range[ra],expected)
  mujoco.mj_forward(m,d)
  for pair in pairs:
   a=m.body('left_'+pair['link']).id;b=m.body('right_'+pair['link']).id
   max_pos=max(max_pos,float(np.linalg.norm(d.xpos[b]-(H@(d.xpos[a]-center)+center))*1000))
   delta=d.xmat[b].reshape(3,3)-(H@d.xmat[a].reshape(3,3)@S);max_rot=max(max_rot,float(abs(delta).max()))
 # Eight-decimal quaternion rounding accumulates through the joint chain.
 assert max_pos<.001 and max_rot<2e-7, (max_pos, max_rot)
 all_results[name]={'status':'passed','mirror_plane_normal':normal.tolist(),'tilt_deg':math.degrees(math.asin(normal[2])),
 'mirrored_pose_samples':17,'max_joint_origin_mirror_error_mm':max_pos,'max_rotation_matrix_mirror_error':max_rot,'pairs':pairs}
(P/'reports').mkdir(exist_ok=True)
(P/'reports/symmetry_check.json').write_text(json.dumps(all_results,indent=2)+'\n')
print(json.dumps(all_results['l0'],indent=2))
