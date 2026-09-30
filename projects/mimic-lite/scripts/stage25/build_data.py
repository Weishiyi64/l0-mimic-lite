"""Build geometrically consistent held-stance / moving-upper references."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import mujoco
from types import SimpleNamespace

def least_squares(fun, initial, **kwargs):
    """Small finite-difference IK solve; fail closed on an unreachable stance."""
    x=np.asarray(initial,dtype=float)
    for _ in range(100):
        r=fun(x)
        if np.max(np.abs(r))<1e-9:return SimpleNamespace(x=x,success=True,message='converged',fun=r)
        jac=np.column_stack([(fun(x+np.eye(len(x))[i]*1e-6)-r)/1e-6 for i in range(len(x))])
        dx=np.linalg.lstsq(jac,-r,rcond=None)[0]
        for scale in [1.,.5,.25,.125,.0625]:
            candidate=x+scale*dx
            if np.linalg.norm(fun(candidate))<np.linalg.norm(r):x=candidate;break
        else:break
    r=fun(x)
    return SimpleNamespace(x=x,success=np.max(np.abs(r))<1e-5,message='final residual',fun=r)

def build(model_path,source,destination):
    model=mujoco.MjModel.from_xml_path(str(model_path));data=mujoco.MjData(model)
    names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,i) for i in range(model.njnt) if model.jnt_type[i]!=mujoco.mjtJoint.mjJNT_FREE]
    assert len(names)==21
    ids={n:mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in names}
    qi={n:int(model.jnt_qposadr[i]) for n,i in ids.items()}
    lower=[n for n in names if any(x in n for x in ('hip','knee','ankle'))]
    upper=[n for n in names if n not in lower];assert len(lower)==12 and len(upper)==9
    footb=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,s+'_ankle_roll_link') for s in ['left','right']]
    footg=[i for i in range(model.ngeom) if model.geom_type[i]==mujoco.mjtGeom.mjGEOM_CAPSULE and 'ankle' in (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(model.geom_bodyid[i])) or '') and model.geom_contype[i]!=0]
    assert len(footg)==8
    def clearance():return min(data.geom_xpos[i,2]-abs(data.geom_xmat[i].reshape(3,3)[2,2])*model.geom_size[i,1]-model.geom_size[i,0] for i in footg)
    data.qpos[:]=model.qpos0;data.qpos[:3]=[0,0,.6];data.qpos[3:7]=[1,0,0,0]
    for n in names:data.qpos[qi[n]]=0
    mujoco.mj_forward(model,data);data.qpos[2]-=clearance();mujoco.mj_forward(model,data)
    zero=data.qpos.copy();footpos=data.xpos[footb].copy();footrot=data.xmat[footb].copy()
    destination.mkdir(parents=True,exist_ok=True);manifest={'poses':[],'joint_names':names,'lower_joint_names':lower,'upper_joint_names':upper,'files':{}}
    files=sorted(source.glob('*.npz'));assert len(files)==45
    for knee in [0,15,30,45,60]:
        radians=np.deg2rad(knee)
        def setpose(x):
            data.qpos[:]=zero;data.qpos[0]=x[10];data.qpos[2]=x[11]
            for index,side in enumerate(['left','right']):
                data.qpos[qi[side+'_knee_joint']]=radians
                for j,suffix in enumerate(['hip_pitch','hip_roll','hip_yaw','ankle_pitch','ankle_roll']):data.qpos[qi[side+'_'+suffix+'_joint']]=x[index*5+j]
            mujoco.mj_forward(model,data)
        def residual(x):
            setpose(x)
            return np.concatenate([(data.xpos[footb]-footpos).ravel(),.1*(data.xmat[footb]-footrot).ravel(),[.1*(x[0]+radians/2),.1*(x[5]+radians/2)]])
        fit=least_squares(residual,[-radians/2,0,0,-radians/2,0]*2+[0,zero[2]*np.cos(radians/2)],max_nfev=500,xtol=1e-12,ftol=1e-12,gtol=1e-12)
        setpose(fit.x);pose=data.qpos.copy()
        assert fit.success and np.max(np.abs(residual(fit.x)))<1e-5,(knee,fit.message,fit.fun)
        assert abs(clearance())<1e-5
        for n in names:
            if model.jnt_limited[ids[n]]:assert model.jnt_range[ids[n],0]-1e-6<=pose[qi[n]]<=model.jnt_range[ids[n],1]+1e-6,(knee,n)
        # No deeply penetrating robot-robot collision in the neutral-upper stance.
        bad=[float(c.dist) for c in data.contact if c.dist<-.001 and model.geom_bodyid[c.geom1]!=0 and model.geom_bodyid[c.geom2]!=0]
        assert not bad,(knee,bad)
        pose_name=f'knee_{knee:02d}';folder=destination/pose_name/'motions';folder.mkdir(parents=True,exist_ok=True)
        entry={'name':pose_name,'knee_deg':knee,'root_pos':pose[:3].tolist(),'joint_pos':{n:float(pose[qi[n]]) for n in names},'foot_position_error_m':float(np.max(np.abs(data.xpos[footb]-footpos))),'foot_clearance_m':float(clearance())}
        manifest['poses'].append(entry)
        for src in files:
            with np.load(src) as z:original=z['qpos'].copy();fps=float(np.asarray(z['fps']).reshape(-1)[0])
            assert fps==50 and original.shape[1]==28
            clip=np.tile(np.concatenate([pose[:7],[pose[qi[n]] for n in names]]),(len(original),1)).astype(np.float32)
            for n in upper:clip[:,7+names.index(n)]=original[:,7+names.index(n)]
            # Hold first/last upper poses for 2 seconds: no artificial jump between source frames.
            clip=np.concatenate([np.tile(clip[0],(100,1)),clip,np.tile(clip[-1],(100,1))])
            assert np.isfinite(clip).all()
            for n in lower:assert np.ptp(clip[:,7+names.index(n)])==0
            out=folder/src.name;np.savez_compressed(out,qpos=clip,joint_pos=clip[:,7:],foot_contact=np.ones((len(clip),2),dtype=np.bool_),fps=np.array([50.],np.float32))
            manifest['files'][out.relative_to(destination).as_posix()]={'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'frames':len(clip)}
    for knee in [0,15,30,45,60]:
        name=f'knee_{knee:02d}'
        metadata={'format_version':2,
                  'mjcf':'/data/home/zsj/l0_mimic-lite/projects/mimic-lite/mimic_lite/assets/l0_v2/xmls/l0_v2.xml',
                  'qpos_dim':28,'qpos_names':['root_x','root_y','root_z','root_qw','root_qx','root_qy','root_qz']+names,
                  'dataset_name':'stage25_'+name,'motions_subdir':'motions','fps':50.0,'timestep':.02,
                  'num_motions':45,'total_frames':sum(v['frames'] for f,v in manifest['files'].items() if f.startswith(name+'/')),
                  'source':{'type':'held_lower_reference','knee_degrees':knee}}
        (destination/name/'manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    assert len(manifest['files'])==225
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({'status':'PASS','poses':manifest['poses'],'clips':225}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();build(a.model,a.source,a.output)
