"""Check URDF/MJCF geometry, dynamics, kinematics and self-collision filters.
Run with a Python environment containing numpy, scipy and mujoco.
"""
import argparse
import json
import hashlib
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from l0_constants import MOTOR_SPECS, JOINT_MOTORS

FOOT_CAPSULE_RADIUS = 0.008
FOOT_CAPSULE_SEGMENTS = np.array([
    [[0.040, 0.030, -0.026], [0.060, 0.030, -0.026]],
    [[0.040, -0.030, -0.026], [0.060, -0.030, -0.026]],
    [[-0.075, 0.030, -0.026], [-0.055, 0.030, -0.026]],
    [[-0.075, -0.030, -0.026], [-0.055, -0.030, -0.026]],
])

def vec(text):
    return np.fromstring(text, sep=' ')

def urdf_pose(element):
    o = element.find('origin')
    t = np.eye(4)
    if o is not None:
        t[:3, 3] = vec(o.get('xyz', '0 0 0'))
        t[:3, :3] = Rotation.from_euler('xyz', vec(o.get('rpy', '0 0 0'))).as_matrix()
    return t

def mj_pose(element):
    t = np.eye(4)
    t[:3, 3] = vec(element.get('pos', '0 0 0'))
    q = vec(element.get('quat', '1 0 0 0'))
    t[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    return t

def urdf_inertia(element):
    a = element.find('inertia').attrib
    i = np.array([[float(a['i'+x+y]) if 'i'+x+y in a else float(a['i'+y+x])
                   for y in 'xyz'] for x in 'xyz'])
    r = urdf_pose(element)[:3, :3]
    return r @ i @ r.T

def check(urdf_path, xml_path):
    u, x = ET.parse(urdf_path).getroot(), ET.parse(xml_path).getroot()
    links = {l.get('name'): l for l in u.findall('link') if l.find('inertial') is not None}
    joints = {j.get('name'): j for j in u.findall('joint') if j.get('type') == 'revolute'}
    bodies = {b.get('name'): b for b in x.iter('body')}
    assets = {a.get('name'): a for a in x.findall('asset/mesh')}
    parents = {c.get('name'): b.get('name') for b in x.iter('body') for c in b.findall('body')}
    foot_capsule_size = vec(x.find(".//default[@class='foot_capsule']/geom").get('size'))
    errors = []
    max_inertia_error = 0.0
    def expect(test, message):
        if not test:
            errors.append(message)
    def same(a, b):
        # Eight decimal places: allow scalar rounding and pose conversion error.
        return np.allclose(a, b, atol=5e-8, rtol=0)
    expect(same(foot_capsule_size, [FOOT_CAPSULE_RADIUS]), 'Foot capsule radius differs from L0 V2')
    for side in ('left', 'right'):
        foot_geoms = [bodies[f'{side}_ankle_roll_link'].find(f"geom[@name='{side}_foot{i}_collision']")
                      for i in range(1, 5)]
        expect(all(g is not None and g.get('class') == 'foot_capsule' for g in foot_geoms),
               side+': four foot capsules missing')
        if all(g is not None for g in foot_geoms):
            segments = np.array([vec(g.get('fromto')) for g in foot_geoms]).reshape(4, 2, 3)
            expect(same(segments, FOOT_CAPSULE_SEGMENTS), side+': foot capsules differ from L0 V2')
    fixed_frames = {j.find('child').get('link'): j for j in u.findall('joint')
                    if j.get('type') == 'fixed' and j.find('child').get('link') not in links}
    expect(set(bodies) == set(links) | set(fixed_frames), 'Link/body name sets differ')
    for name, joint in fixed_frames.items():
        body = bodies[name]
        expect(parents.get(name) == joint.find('parent').get('link'), name+': fixed parent')
        expect(body.find('joint') is None and body.find('freejoint') is None, name+': fixed frame has DOF')
        expect(same(urdf_pose(joint), mj_pose(body)), name+': fixed frame pose')
    for name, l in links.items():
        b = bodies[name]
        ui, mi = l.find('inertial'), b.find('inertial')
        expect(same(float(ui.find('mass').get('value')), float(mi.get('mass'))), name+': mass')
        expect(same(urdf_pose(ui)[:3, 3], mj_pose(mi)[:3, 3]), name+': COM')
        if mi.get('fullinertia'):
            xx, yy, zz, xy, xz, yz = vec(mi.get('fullinertia'))
            im = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        else:
            r = mj_pose(mi)[:3, :3]
            im = r @ np.diag(vec(mi.get('diaginertia'))) @ r.T
        err = float(np.max(abs(im-urdf_inertia(ui))))
        max_inertia_error = max(max_inertia_error, err)
        expect(err < 2e-8, name+': inertia tensor')
        for kind in ['visual', 'collision']:
            ug = l.findall(kind)
            mg = [g for g in b.findall('geom') if g.get('class') == kind]
            if kind == 'collision':
                mg += [g for g in b.findall('geom') if g.get('class') == 'foot_capsule']
            expect(len(ug) == len(mg), name+': '+kind+' count')
            for a, g in zip(ug, mg):
                shape = list(a.find('geometry'))[0]
                if g.get('class') == 'foot_capsule':
                    # Isaac Lab's URDF loader converts these cylinders to
                    # capsules.  MJCF expresses the same geometry directly
                    # with segment endpoints.
                    endpoints = vec(g.get('fromto')).reshape(2, 3)
                    pose = urdf_pose(a)
                    expect(a.get('name') == g.get('name'), name+': foot collision name')
                    expect(shape.tag == 'cylinder', name+': foot collision shape')
                    expect(same(pose[:3, 3], endpoints.mean(axis=0)), name+': foot collision center')
                    axis = endpoints[1] - endpoints[0]
                    length = np.linalg.norm(axis)
                    expect(same(pose[:3, 2], axis / length), name+': foot collision axis')
                    expect(same(float(shape.get('radius')), foot_capsule_size[0]), name+': foot collision radius')
                    expect(same(float(shape.get('length')), length), name+': foot collision length')
                else:
                    expect(same(urdf_pose(a), mj_pose(g)), name+': '+kind+' origin')
                    expect(shape.tag == g.get('type'), name+': '+kind+' shape')
                if shape.tag == 'mesh':
                    asset = assets[g.get('mesh')]
                    up = (urdf_path.parent/shape.get('filename')).resolve()
                    mp = (xml_path.parent/asset.get('file')).resolve()
                    expect(up == mp and up.is_file(), name+': '+kind+' mesh path')
                    expect(same(vec(shape.get('scale','1 1 1')),vec(asset.get('scale','1 1 1'))), name+': mesh scale')
                elif g.get('class') != 'foot_capsule':
                    size = ([float(shape.get('radius'))] if shape.tag=='sphere' else
                            vec(shape.get('size'))/2 if shape.tag=='box' else
                            [float(shape.get('radius')),float(shape.get('length'))/2])
                    expect(same(size,vec(g.get('size'))),name+': '+kind+' size')
    for name, j in joints.items():
        child=j.find('child').get('link'); b=bodies[child]; mj=b.find('joint');limit=j.find('limit')
        expect(parents.get(child)==j.find('parent').get('link'), name+': parent')
        expect(same(urdf_pose(j),mj_pose(b)),name+': origin')
        expect(mj.get('name')==name and mj.get('type')=='hinge',name+': type/name')
        expect(same(vec(j.find('axis').get('xyz')),vec(mj.get('axis'))),name+': axis')
        expect(same(vec(mj.get('range')),[float(limit.get('lower')),float(limit.get('upper'))]),name+': range')
    m=mujoco.MjModel.from_xml_path(str(xml_path))
    expect(m.njnt==len(joints)+1 and m.nv==len(joints)+6,'Floating base/DOF mismatch')
    compiled_inertia_error=0.0
    for name,l in links.items():
        bid=m.body(name).id;r=Rotation.from_quat(m.body_iquat[bid][[1,2,3,0]]).as_matrix()
        err=float(np.max(abs(r@np.diag(m.body_inertia[bid])@r.T-urdf_inertia(l.find('inertial')))))
        compiled_inertia_error=max(compiled_inertia_error,err)
        expect(err<2e-8,name+': compiled inertia')
    for name,j in joints.items():
        jid=m.joint(name).id;motor=m.actuator(name+'_ctrl').id;effort=float(j.find('limit').get('effort'))
        spec=MOTOR_SPECS[JOINT_MOTORS[name]]
        expect(same(float(j.find('limit').get('velocity')),spec['velocity']),name+': URDF velocity')
        expect(same(effort,spec['effort']),name+': URDF effort')
        expect(same(m.dof_armature[m.jnt_dofadr[jid]],spec['armature']),name+': armature')
        expect(same(m.numeric('velocity_limit_'+name).data,[spec['velocity']]),name+': XML velocity metadata')
        expect(bool(m.jnt_limited[jid]),name+': limits disabled')
        expect(bool(m.actuator_forcelimited[motor]) and same(m.actuator_forcerange[motor],[-effort,effort]),name+': actuator effort limit missing')
    exclusions={frozenset((e.get('body1'),e.get('body2'))) for e in x.findall('contact/exclude')}
    expected_extra={frozenset((s+'_knee_link',s+'_ankle_roll_link')) for s in ['left','right']}
    expect(expected_extra<=exclusions,'Same-side knee/ankle_roll exclusions missing')
    for pair in exclusions:
        a,b=tuple(pair)
        expect(parents.get(a)==b or parents.get(b)==a or pair in expected_extra,'Unexpected nonadjacent exclusion: '+str(pair))
    expect(not(m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)),'Parent collision filtering disabled')
    for b in bodies.values():
        for g in b.findall('geom'):
            gid=m.geom(g.get('name')).id
            wanted=1 if g.get('class') in {'collision', 'foot_capsule'} else 0
            expect(m.geom_contype[gid]==wanted and m.geom_conaffinity[gid]==wanted,g.get('name')+': collision mask')
    # Independent forward kinematics from the URDF at zero and random configurations.
    d=mujoco.MjData(m); rng=np.random.default_rng(17); worst_fk=0.0; max_self_contacts=0; max_self_force=0.0
    for sample in range(9):
        mujoco.mj_resetData(m,d);angles={}
        for name,j in joints.items():
            lim=j.find('limit');q=0.0 if sample==0 else rng.uniform(float(lim.get('lower')),float(lim.get('upper')))
            angles[name]=q;d.qpos[m.jnt_qposadr[m.joint(name).id]]=q
        mujoco.mj_forward(m,d)
        transforms={'base_link':mj_pose(bodies['base_link'])}
        pending=list(joints.values()) + list(fixed_frames.values())
        while pending:
            progressed=False
            for j in pending[:]:
                parent=j.find('parent').get('link');child=j.find('child').get('link')
                if parent not in transforms:continue
                r=np.eye(4)
                if j.get('type') != 'fixed':
                    r[:3,:3]=Rotation.from_rotvec(vec(j.find('axis').get('xyz'))*angles[j.get('name')]).as_matrix()
                transforms[child]=transforms[parent]@urdf_pose(j)@r;pending.remove(j);progressed=True
            assert progressed,'URDF tree is disconnected'
        for name,t in transforms.items():
            bid=m.body(name).id
            err=max(float(np.max(abs(d.xpos[bid]-t[:3,3]))),float(np.max(abs(d.xmat[bid].reshape(3,3)-t[:3,:3]))))
            worst_fk=max(worst_fk,err)
        count=0
        for idx,c in enumerate(d.contact):
            a,b=int(m.geom_bodyid[c.geom1]),int(m.geom_bodyid[c.geom2])
            if a and b:
                count+=1;pair=frozenset((m.body(a).name,m.body(b).name));expect(pair not in exclusions,'Excluded pair generated contact')
                wrench=np.zeros(6);mujoco.mj_contactForce(m,d,idx,wrench);max_self_force=max(max_self_force,float(np.linalg.norm(wrench[:3])))
        max_self_contacts=max(max_self_contacts,count)
    # Accumulated rounding along the kinematic chain.
    expect(worst_fk<2e-7,'Forward kinematics differs')
    # Smoke test only: an uncontrolled robot is not expected to stand.
    mujoco.mj_resetData(m,d)
    for _ in range(100):mujoco.mj_step(m,d)
    expect(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)),'Nonfinite dynamics')
    warnings=[{'index':i,'number':int(w.number)} for i,w in enumerate(d.warning) if w.number]
    expect(not warnings,'MuJoCo runtime warnings')
    return {'status':'passed' if not errors else 'failed','mujoco_version':mujoco.__version__,
            'urdf_sha256':hashlib.sha256(urdf_path.read_bytes()).hexdigest(),
            'xml_sha256':hashlib.sha256(xml_path.read_bytes()).hexdigest(),
            'errors':errors,'links':len(links),'revolute_joints':len(joints),'collision_geoms':len(u.findall('link/collision')),
            'total_mass_kg':float(m.body_mass.sum()),'max_xml_inertia_error':max_inertia_error,
            'max_compiled_inertia_error':compiled_inertia_error,'fk_samples':9,'max_fk_error':worst_fk,
            'max_self_contacts_in_samples':max_self_contacts,'max_self_contact_force_N':max_self_force,
            'smoke_steps':100,'runtime_warnings':warnings,
            'limitations':['Velocity limits require controller enforcement; no direct MJCF hinge velocity cap.',
                          'Mesh collision uses MuJoCo convex geometry, not arbitrary concave STL surfaces.',
                          'Smoke test is not a stability or full-range collision-clearance certification.',
                          'Isaac Lab Python settings are inherited and were not runtime-tested.']}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--urdf',type=Path,default=ROOT/'urdf/l0.urdf');parser.add_argument('--xml',type=Path,default=ROOT/'mjcf/l0.xml');parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=check(args.urdf.resolve(),args.xml.resolve());text=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text+'\n')
    print(text)
    raise SystemExit(0 if result['status']=='passed' else 1)
