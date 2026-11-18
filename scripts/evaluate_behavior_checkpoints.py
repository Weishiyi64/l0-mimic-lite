"""Matched deployment tests for turning touchdown, running swing and stop/go."""
from __future__ import annotations
import argparse,contextlib,hashlib,io,json,os,sys
from collections import deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np
import mujoco
from scripts import sim2sim_l0 as deploy
from scripts.evaluate_turn_symmetry import mirror_map,session


class FootMetrics:
    def __init__(self):
        self.air=np.zeros(2);self.prev=np.zeros(2,dtype=bool)
        self.pending=[None,None];self.events=[];self.swings=[]
    def finish(self,foot):
        ev=self.pending[foot]
        if ev is None:return
        times=ev.pop('first_times')
        finite=times[np.isfinite(times)]
        ev['contact_spread_ms']=float((finite.max()-finite.min())*1000) if len(finite)==4 else None
        ev['missing_capsules_60ms']=int(4-len(finite))
        self.events.append(ev);self.pending[foot]=None
    def update(self,t,mask,model,data,foot_bodies,geom_ids,analysis_start):
        for foot in range(2):
            contact=bool(mask[foot].any())
            if contact and not self.prev[foot] and self.air[foot]>=.06:
                if t-self.air[foot]>=analysis_start:
                    self.swings.append({'time':float(t),'foot':foot,'air_s':float(self.air[foot])})
                    self.finish(foot)
                    matrix=data.xmat[foot_bodies[foot]].reshape(3,3)
                    roll=np.arctan2(matrix[2,1],matrix[2,2])
                    pitch=np.arcsin(np.clip(-matrix[2,0],-1.,1.))
                    inner=[1,3] if foot==0 else [0,2];outer=[i for i in range(4) if i not in inner]
                    z=data.geom_xpos[geom_ids[foot],2]
                    self.pending[foot]={'time':float(t),'foot':foot,'air_s':float(self.air[foot]),
                        'abs_roll_deg':float(abs(np.rad2deg(roll))),
                        'abs_pitch_deg':float(abs(np.rad2deg(pitch))),
                        'inner_minus_outer_mm':float((z[inner].mean()-z[outer].mean())*1000),
                        'inner_only_onset':bool(mask[foot,inner].any() and not mask[foot,outer].any()),
                        'inner_first_over1mm':bool(mask[foot,inner].any() and not mask[foot,outer].any() and z[inner].mean()-z[outer].mean()<-.001),
                        'all4_onset':bool(mask[foot].all()),'all4_within20ms':False,
                        'first_times':np.full(4,np.nan)}
            self.air[foot]=0. if contact else self.air[foot]+model.opt.timestep
            self.prev[foot]=contact
            ev=self.pending[foot]
            if ev is not None:
                age=t-ev['time']
                if age<=.0600001:
                    new=mask[foot]&~np.isfinite(ev['first_times'])
                    ev['first_times'][new]=t
                    if age<=.0200001 and mask[foot].all():ev['all4_within20ms']=True
                if age>=.06:self.finish(foot)


def command_at(kind,value,t):
    if kind=='turn':return np.array([0.,0.,value if t>=2 else 0.])
    if kind=='run':return np.array([value*np.clip((t-2)/2,0,1),0.,0.])
    if kind=='stand':return np.zeros(3)
    return np.array([value if 2<=t<6 or 8<=t<12 else 0.,0.,0.])


def mean_or_none(x):return float(np.mean(x)) if len(x) else None


def evaluate(job):
    item,kind,value,seed,stress,out=job
    key=f"{item['name']}_{kind}_{value}_seed{seed}_stress{int(stress)}"
    cache=Path(out)/'traces'/(key+'.json')
    if cache.exists():
        saved=json.loads(cache.read_text())
        if saved.get('checkpoint_sha256')==item['checkpoint_sha256']:
            return saved['row'],saved['events'],saved['swings']
    with contextlib.redirect_stdout(io.StringIO()):
        names,default,default_mj,kp,kd,scales,history_len=deploy.load_policy_metadata(item['onnx'],deploy.JOINT_ORDER_MJ)
    policy=session(item['onnx'])
    model=mujoco.MjModel.from_xml_path(str(ROOT/deploy.XML_PATH));model.opt.timestep=.001
    compiled=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,j) for j in range(model.njnt) if model.jnt_type[j]!=mujoco.mjtJoint.mjJNT_FREE]
    if compiled!=deploy.JOINT_ORDER_MJ or model.nu!=len(names):raise ValueError('Deployment layout mismatch')
    data=mujoco.MjData(model)
    geom_ids=np.array([[model.geom(f'{side}_foot{i}_collision').id for i in range(1,5)] for side in ('left','right')])
    foot_map={int(g):(f,i) for f in range(2) for i,g in enumerate(geom_ids[f])}
    bodies=[model.body(f'{side}_ankle_roll_link').id for side in ('left','right')]
    if stress:model.geom_friction[geom_ids.ravel(),0]=.6
    if seed:
        rng=np.random.default_rng(seed)
        data.qpos[3:7]=deploy.quaternion_from_euler(*rng.normal(0,.01,3))
        data.qpos[7:]+=rng.normal(0,.01,len(names));data.qvel[:]=rng.normal(0,.01,model.nv)
    if kind=='turn' and value<0:
        index,sign=mirror_map(deploy.JOINT_ORDER_MJ)
        data.qpos[1]*=-1;data.qpos[3:7]*=[1,-1,1,-1]
        data.qpos[7:]=data.qpos[7:][index]*sign
        data.qvel[:3]*=[1,-1,1];data.qvel[3:6]*=[-1,1,-1]
        data.qvel[6:]=data.qvel[6:][index]*sign
    mujoco.mj_forward(model,data)
    pi=np.array([deploy.JOINT_ORDER_MJ.index(name) for name in names]);mi=np.array([names.index(name) for name in deploy.JOINT_ORDER_MJ])
    target=default_mj.copy();delay=deque([target.copy() for _ in range(2 if stress else 0)])
    actions=np.zeros(len(names),np.float32);history=np.zeros((history_len,9+3*len(names)),np.float32)
    tn=deploy.build_tn_groups(deploy.JOINT_ORDER_MJ);force=np.zeros(6);feet=FootMetrics()
    duration=17 if kind=='turn' else (12 if kind=='stand' else 16)
    analysis_start=5 if kind=='turn' else (2 if kind=='stand' else 6)
    records=[];joint_vel_records=[];foot_pose_records=[];fall_time=None;fall_stage=None
    for step in range(round(duration/.02)):
        t=step*.02;cmd=command_at(kind,value,t)
        for _ in range(20):
            tau=deploy.pd_control(target,data.qpos[7:],kp,np.zeros_like(kd),data.qvel[6:],kd)
            data.ctrl[:]=deploy.apply_tn_limits_numpy(tau,data.qvel[6:],tn)
            mujoco.mj_step(model,data)
            if kind!='stopgo':
                mask=np.zeros((2,4),dtype=bool)
                for ci in range(data.ncon):
                    c=data.contact[ci];g1,g2=int(c.geom1),int(c.geom2)
                    if g1 in foot_map and model.geom_bodyid[g2]==0:g=g1
                    elif g2 in foot_map and model.geom_bodyid[g1]==0:g=g2
                    else:continue
                    mujoco.mj_contactForce(model,data,ci,force)
                    if force[0]>1:mask[foot_map[g]]=True
                feet.update(data.time,mask,model,data,bodies,geom_ids,analysis_start)
        frame=np.zeros(history.shape[1],np.float32);n=len(names)
        frame[:3]=scales['ang_vel']*data.qvel[3:6]
        frame[3:6]=deploy.quat_rotate_inverse_np(data.qpos[3:7],np.array([0.,0.,-1.]))
        frame[6:9]=scales['commands']*cmd
        frame[9:9+n]=scales['dof_pos']*(data.qpos[7:][pi]-default)
        frame[9+n:9+2*n]=scales['dof_vel']*data.qvel[6:][pi]
        frame[9+2*n:]=actions
        if step==0:history[:]=frame
        else:history[:-1]=history[1:];history[-1]=frame
        actions=policy.run(None,{'obs':history.reshape(1,-1)})[0].reshape(-1)
        if not np.isfinite(actions).all() or not np.isfinite(data.qpos).all():raise RuntimeError('Nonfinite simulation')
        next_target=(actions*scales['action']+default)[mi]
        if stress:delay.append(next_target);target=delay.popleft()
        else:target=next_target
        roll,pitch,yaw=deploy.euler_from_quaternion(data.qpos[3:7])
        vel=deploy.quat_rotate_inverse_np(deploy.yaw_quat_np(data.qpos[3:7]),data.qvel[:3])
        world_omega=deploy.quat_rotate_inverse_np(deploy.quaternion_conjugate(data.qpos[3:7]),data.qvel[3:6])
        foot_delta_w=data.xpos[bodies[1]]-data.xpos[bodies[0]]
        foot_delta_yaw=deploy.quat_rotate_inverse_np(deploy.yaw_quat_np(data.qpos[3:7]),foot_delta_w)
        records.append([data.time,*cmd,*vel[:2],world_omega[2],data.qpos[2],roll,pitch,*data.qpos[:2],foot_delta_yaw[0]])
        joint_vel_records.append(data.qvel[6:18].copy())
        if kind=='stand':
            foot_angles=[]
            for body in bodies:
                matrix=data.xmat[body].reshape(3,3)
                foot_angles.extend((
                    np.arctan2(matrix[2,1],matrix[2,2]),
                    np.arcsin(np.clip(-matrix[2,0],-1.,1.)),
                ))
            foot_pose_records.append([
                data.time,foot_delta_yaw[0],foot_delta_yaw[1],*foot_angles,
                mask[0].sum(),mask[1].sum(),
            ])
        if data.qpos[2]<.22 or abs(roll)>1 or abs(pitch)>1:
            fall_time=float(data.time);fall_stage='initial_stand' if t<2 else ('move' if abs(cmd).sum()>0 else 'stop');break
    trace=np.asarray(records)
    joint_vel_trace=np.asarray(joint_vel_records)
    # Incomplete landing windows at the end are censored rather than treated as failure.
    events=feet.events;swings=feet.swings
    valid=trace[trace[:,0]>=analysis_start]
    air=np.array([x['air_s'] for x in swings])
    row={'policy':item['name'],'iteration':item['iteration'],'kind':kind,'command':value,'seed':seed,'stress':stress,
         'foot_friction':.6 if stress else 1.,'action_delay_ms':40 if stress else 0,
         'fell':fall_time is not None,'fall_time_s':fall_time,'fall_stage':fall_stage,
         'completed_s':float(trace[-1,0]),'steady_s':float(max(0,trace[-1,0]-analysis_start)),
         'actual_vx':mean_or_none(valid[:,4]) if len(valid) else None,
         'actual_yaw':mean_or_none(valid[:,6]) if len(valid) else None,
         'max_abs_roll_deg':float(np.rad2deg(np.abs(trace[:,8]).max())),
         'swing_count':len(air),'air_mean_s':mean_or_none(air),'air_p95_s':float(np.percentile(air,95)) if len(air) else None,
         'air_max_s':float(air.max()) if len(air) else None,'air_over026_pct':float(100*np.mean(air>.260001)) if len(air) else None,
         'step_frequency_hz':float(len(air)/max(.02,trace[-1,0]-analysis_start)) if len(air) else None,
         'landing_count':len(events)}
    for foot,name in enumerate(('left','right')):
        foot_air=np.array([x['air_s'] for x in swings if x['foot']==foot])
        row[f'{name}_air_mean_s']=mean_or_none(foot_air)
        row[f'{name}_air_p95_s']=float(np.percentile(foot_air,95)) if len(foot_air) else None
    for key in ('inner_only_onset','inner_first_over1mm','all4_onset','all4_within20ms'):
        row[key+'_pct']=float(100*np.mean([e[key] for e in events])) if events else None
    row['touchdown_abs_roll_mean_deg']=mean_or_none([e['abs_roll_deg'] for e in events])
    row['touchdown_abs_pitch_mean_deg']=mean_or_none([e['abs_pitch_deg'] for e in events])
    row['contact_spread_mean_ms']=mean_or_none([e['contact_spread_ms'] for e in events if e['contact_spread_ms'] is not None])
    row['missing_capsules_60ms_pct']=float(100*np.mean([e['missing_capsules_60ms']>0 for e in events])) if events else None
    if kind=='stand':
        stationary=joint_vel_trace[trace[:,0]>=analysis_start]
        base_speed=np.linalg.norm(valid[:,4:6],axis=1)
        foot_pose=np.asarray(foot_pose_records)
        foot_pose=foot_pose[foot_pose[:,0]>=analysis_start]
        row['stationary_joint_vel_rms']=float(np.sqrt(np.mean(np.square(stationary)))) if len(stationary) else None
        row['stationary_joint_vel_abs_p95']=float(np.percentile(np.abs(stationary),95)) if len(stationary) else None
        row['stationary_joint_vel_abs_max']=float(np.max(np.abs(stationary))) if len(stationary) else None
        row['stationary_joint_vel_rms_by_joint']=np.sqrt(np.mean(np.square(stationary),axis=0)).tolist() if len(stationary) else None
        row['stationary_joint_vel_abs_p95_by_joint']=np.percentile(np.abs(stationary),95,axis=0).tolist() if len(stationary) else None
        row['stationary_base_speed_rms']=float(np.sqrt(np.mean(np.square(base_speed)))) if len(base_speed) else None
        row['stationary_foot_x_gap_mean_m']=float(np.mean(np.abs(foot_pose[:,1]))) if len(foot_pose) else None
        row['stationary_foot_x_gap_p95_m']=float(np.percentile(np.abs(foot_pose[:,1]),95)) if len(foot_pose) else None
        row['stationary_foot_y_spacing_mean_m']=float(np.mean(np.abs(foot_pose[:,2]))) if len(foot_pose) else None
        row['stationary_foot_abs_roll_mean_deg']=float(np.rad2deg(np.mean(np.abs(foot_pose[:,3:7:2])))) if len(foot_pose) else None
        row['stationary_foot_abs_roll_p95_deg']=float(np.rad2deg(np.percentile(np.abs(foot_pose[:,3:7:2]),95))) if len(foot_pose) else None
        row['stationary_foot_abs_pitch_mean_deg']=float(np.rad2deg(np.mean(np.abs(foot_pose[:,4:7:2])))) if len(foot_pose) else None
        row['stationary_foot_abs_pitch_p95_deg']=float(np.rad2deg(np.percentile(np.abs(foot_pose[:,4:7:2]),95))) if len(foot_pose) else None
        row['stationary_all4_contact_pct']=float(100*np.mean(foot_pose[:,7:9]==4)) if len(foot_pose) else None
        row['stationary_contact_capsules_mean']=float(np.mean(foot_pose[:,7:9])) if len(foot_pose) else None
    if kind=='stopgo':
        move=trace[((trace[:,0]>=4)&(trace[:,0]<6))|((trace[:,0]>=10)&(trace[:,0]<12))]
        stopped=trace[((trace[:,0]>=7)&(trace[:,0]<8))|((trace[:,0]>=15)&(trace[:,0]<=16.01))]
        stop_transient=trace[((trace[:,0]>=6)&(trace[:,0]<8))|((trace[:,0]>=12)&(trace[:,0]<=16.01))]
        stop_final=trace[((trace[:,0]>=7.5)&(trace[:,0]<8))|((trace[:,0]>=15.5)&(trace[:,0]<=16.01))]
        row['move_vx']=mean_or_none(move[:,4]) if len(move) else None
        row['stop_residual_m_s']=mean_or_none(np.linalg.norm(stopped[:,4:6],axis=1)) if len(stopped) else None
        row['stop_foot_x_gap_mean_m']=mean_or_none(np.abs(stopped[:,-1])) if len(stopped) else None
        row['stop_foot_x_gap_p95_m']=float(np.percentile(np.abs(stopped[:,-1]),95)) if len(stopped) else None
        row['stop_foot_x_gap_peak_m']=float(np.max(np.abs(stop_transient[:,-1]))) if len(stop_transient) else None
        row['stop_foot_x_gap_final_m']=mean_or_none(np.abs(stop_final[:,-1])) if len(stop_final) else None
        row['stop_foot_x_gap_signed_final_m']=mean_or_none(stop_final[:,-1]) if len(stop_final) else None
        latencies=[]
        for start in (6.,12.):
            stop=trace[(trace[:,0]>=start)&(trace[:,0]<start+2)]
            slow=np.linalg.norm(stop[:,4:6],axis=1)<.1
            sustained=[i for i in range(max(0,len(slow)-14)) if slow[i:i+15].all()]
            latencies.append(float(stop[sustained[0],0]-start) if sustained else None)
        row['stop_settle_s']=latencies
        row['success']=bool(not row['fell'] and len(move)>=190 and len(stopped)>=95 and row['move_vx']*np.sign(value)>=.7*abs(value) and row['stop_residual_m_s']<=.15)
    key=f"{item['name']}_{kind}_{value}_seed{seed}_stress{int(stress)}"
    np.savez_compressed(Path(out)/'traces'/(key+'.npz'),trace=trace)
    tmp=cache.with_suffix('.json.tmp')
    tmp.write_text(json.dumps({'checkpoint_sha256':item['checkpoint_sha256'],'row':row,'events':events,'swings':swings})+'\n');tmp.replace(cache)
    return row,events,swings


def aggregate(rows,policies):
    result=[]
    def avg(rs,key):return mean_or_none([r[key] for r in rs if r.get(key) is not None])
    for item in policies:
        name=item['name'];rs=[r for r in rows if r['policy']==name]
        for kind in ('turn','run','stand','stopgo'):
            for stress in ([False,True] if kind=='stopgo' else [False]):
                subset=[r for r in rs if r['kind']==kind and r['stress']==stress]
                if not subset:continue
                successful=[r for r in subset if not r['fell']]
                record={'policy':name,'iteration':item['iteration'],'kind':kind,'stress':stress,'trials':len(subset),'falls':sum(r['fell'] for r in subset),'survivors':len(successful)}
                for key in ('actual_vx','actual_yaw','air_mean_s','air_p95_s','air_max_s','air_over026_pct','left_air_mean_s','left_air_p95_s','right_air_mean_s','right_air_p95_s','step_frequency_hz','inner_only_onset_pct','inner_first_over1mm_pct','all4_onset_pct','all4_within20ms_pct','touchdown_abs_roll_mean_deg','touchdown_abs_pitch_mean_deg','contact_spread_mean_ms','missing_capsules_60ms_pct','stationary_joint_vel_rms','stationary_joint_vel_abs_p95','stationary_joint_vel_abs_max','stationary_base_speed_rms','stationary_foot_x_gap_mean_m','stationary_foot_x_gap_p95_m','stationary_foot_y_spacing_mean_m','stationary_foot_abs_roll_mean_deg','stationary_foot_abs_roll_p95_deg','stationary_foot_abs_pitch_mean_deg','stationary_foot_abs_pitch_p95_deg','stationary_all4_contact_pct','stationary_contact_capsules_mean','move_vx','stop_residual_m_s','stop_foot_x_gap_mean_m','stop_foot_x_gap_p95_m','stop_foot_x_gap_peak_m','stop_foot_x_gap_final_m','stop_foot_x_gap_signed_final_m'):
                    record[key]=avg(successful,key)
                if kind=='stand' and successful:
                    for key in ('stationary_joint_vel_rms_by_joint','stationary_joint_vel_abs_p95_by_joint'):
                        record[key]=np.mean([r[key] for r in successful],axis=0).tolist()
                if kind=='stopgo':record['successes']=sum(r['success'] for r in subset)
                result.append(record)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seeds',type=int,default=3);p.add_argument('--workers',type=int,choices=(1,),default=1,help='Local evaluation is strictly serial');p.add_argument('--focused',action='store_true',help='Run only turn, running and pure-standing comparisons.');p.add_argument('--stopgo-only',action='store_true',help='Run only nominal sudden-stop comparisons.');p.add_argument('--posture-only',action='store_true',help='Run only turning touchdown and pure-standing foot-posture comparisons.');args=p.parse_args()
    out=args.directory.resolve();(out/'traces').mkdir(exist_ok=True)
    policies=json.loads((out/'policies.json').read_text())
    # Require identical deployment gains, ordering, history and scales.
    metadata=[]
    for item in policies:
        metadata.append(session(item['onnx']).get_modelmeta().custom_metadata_map)
    for key in ('joint_names','default_joint_pos','joint_stiffness','joint_damping','action_scale','history_length','ang_vel_scale','commands_scale','dof_pos_scale','dof_vel_scale'):
        base=metadata[0][key]
        for other in metadata[1:]:
            if key in ('joint_names','history_length'):assert other[key]==base,key
            else:np.testing.assert_allclose(np.fromstring(other[key],sep=','),np.fromstring(base,sep=','),rtol=0,atol=1e-10,err_msg=key)
    if args.stopgo_only:cases=[('stopgo',v,False) for v in (1.6,-1.)]
    elif args.posture_only:cases=[('turn',v,False) for v in (1.,-1.,2.,-2.)]+[('stand',0.,False)]
    else:
        cases=[('turn',v,False) for v in (1.,-1.,2.,-2.)]
        cases += [('run',v,False) for v in (.8,1.2,1.6)]
        if args.focused:cases += [('stand',0.,False)]
        else:cases += [('stopgo',v,stress) for stress in (False,True) for v in (1.6,-1.)]
    jobs=[(item,kind,value,seed,stress,str(out)) for kind,value,stress in cases for seed in range(args.seeds) for item in policies]
    rows=[];events=[];swings=[]
    for job in jobs:
        row,ev,sw=evaluate(job);rows.append(row)
        for e in ev:events.append({**e,'policy':row['policy'],'kind':row['kind'],'command':row['command'],'seed':row['seed']})
        for swing in sw:swings.append({**swing,'policy':row['policy'],'kind':row['kind'],'command':row['command'],'seed':row['seed']})
        (out/'runs.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(f"{len(rows)}/{len(jobs)}",json.dumps(row),flush=True)
    summary=aggregate(rows,policies)
    report={'protocol':{'seeds':args.seeds,'cases':cases,'physics_dt_s':.001,'control_dt_s':.02,'normal_friction':1.,'stress_friction':.6,'stress_action_delay_ms':40,'force_threshold_N':1.,'min_air_s':.06,'landing_window_s':.06,'fall_height_m':.22,'fall_tilt_rad':1.,'xml':deploy.XML_PATH,'xml_sha256':hashlib.sha256((ROOT/deploy.XML_PATH).read_bytes()).hexdigest(),'mujoco_version':mujoco.__version__},'policies':policies,'summary':summary,'runs':rows}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'landing_events.json').write_text(json.dumps(events,indent=2)+'\n');(out/'swings.json').write_text(json.dumps(swings,indent=2)+'\n')
    print('SUMMARY',json.dumps(summary),flush=True)


if __name__=='__main__':main()
