"""Five-model paired comparison over all Blender clips; no world-position metrics."""
import json,hashlib,math
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
root=Path(__file__).resolve().parent
labels=['control2','control0','com05_250','com05_500','matched_250','matched_500','refaware_250','refaware_500']
models={l:l for l in labels}
h={}; c={}; results={}; configs={}; provenance={}
for l in labels:
    d=root/'blender'/l
    h[l]=dict(np.load(d/'height_traces/batch_00000.npz'))
    c[l]=dict(np.load(d/'height_traces/com_00000.npz'))
    results[l]=json.loads((d/'results.json').read_text())['clips']
    cfg=OmegaConf.to_container(OmegaConf.load(d/'eval_config.yaml'),resolve=True)
    for key in ['checkpoint_path','motion_role_output']: cfg.pop(key,None)
    configs[l]=cfg
    provenance[l]=json.loads((d/'provenance.json').read_text())
    assert len(results[l])==45 and sum(r['trials'] for r in results[l])==225
    assert configs[l]==configs['control2'],f'config differs: {l}'
clips=json.loads((root/'blender/control2/height_traces/clips.json').read_text()); assert len(clips)==45
n=min(len(v['values']) for v in h.values())
alive=np.logical_and.reduce([v['flags'][:n,...,2].all(-1) for v in h.values()]); alive[:2]=False
verification={'identical_eval_configs_except_checkpoint_output':True,'models':provenance,'reference_and_randomization':{}}
for l in labels:
    np.testing.assert_array_equal(h[l]['clip_ids'],h['control2']['clip_ids'])
    np.testing.assert_array_equal(h[l]['flags'][:n,...,0][alive],h['control2']['flags'][:n,...,0][alive])
    np.testing.assert_allclose(h[l]['values'][:n,...,0][alive],h['control2']['values'][:n,...,0][alive],atol=1e-6)
    qdelta=float(np.max(np.abs(c[l]['reference_qpos'][:n][alive]-c['control2']['reference_qpos'][:n][alive])))
    assert qdelta<1e-5
    verification['reference_and_randomization'][l]={'ref_qpos_max_delta':qdelta,'mass_bitwise_equal':bool(np.array_equal(c[l]['mass'],c['control2']['mass'])),'local_com_bitwise_equal':bool(np.array_equal(c[l]['local_com'],c['control2']['local_com']))}

def foot_frame(point,poly):
    f=poly[...,0,:]-poly[...,3,:]; theta=np.arctan2(f[...,1],f[...,0]); delta=point-poly.mean(-2)
    return np.stack([np.cos(theta)*delta[...,0]+np.sin(theta)*delta[...,1],-np.sin(theta)*delta[...,0]+np.cos(theta)*delta[...,1]],-1)
def select(x,side): return x[np.arange(x.shape[0])[:,None],np.arange(x.shape[1])[None,:],side]
def inverse_rotate(q,v):
    q=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)
    xyz=-q[... ,None,1:]; w=q[...,None,:1]
    t=2*np.cross(xyz,v)
    return v+w*t+np.cross(xyz,t)
refcontact=h['control2']['flags'][:n,...,0]; single=(refcontact.sum(-1)==1)&alive
swing=single[...,None]&~refcontact&(h['control2']['values'][:n,...,0]>=.02)
refside=refcontact.argmax(-1); clipids=h['control2']['clip_ids']
def mean(x): return float(np.mean(x)) if np.size(x) else None
def scale(x,k): return None if x is None else x*k
per_motion=[]; pooled={}
for l in labels:
    v=h[l]['values'][:n]; flags=h[l]['flags'][:n]; cc=c[l]
    error=v[...,1]-v[...,0]; contact=flags[...,1]; count=contact.sum(-1)
    correct=(count==1)&(contact.argmax(-1)==refside)
    rp=select(cc['polygons'][:n,:,0],refside); ap=select(cc['polygons'][:n,:,1],refside)
    com_delta=foot_frame(cc['actual_com'][:n,:,:2],ap)-foot_frame(cc['ref_com'][:n,:,:2],rp)
    com_error=np.linalg.norm(com_delta,axis=-1)
    ref_local_feet=inverse_rotate(cc['reference_qpos'][:n,:,3:7],cc['foot_pair'][:n,:,0]-cc['root_pair'][:n,:,0,None,:])
    act_local_feet=inverse_rotate(cc['actual_root_quat'][:n],cc['foot_pair'][:n,:,1]-cc['root_pair'][:n,:,1,None,:])
    foot_relative_sq=np.sum((act_local_feet-ref_local_feet)**2,axis=-1).mean(-1)
    contact_mismatch=(contact!=refcontact).mean(-1)
    def stats(sel):
        hm=swing&sel[None,:,None]; sm=single&sel[None,:]; am=alive&sel[None,:]; x=error[hm]
        return {'height_samples':int(hm.sum()),'support_samples':int(sm.sum()),
         'foot_root_relative_rmse_cm':float(np.sqrt(np.mean(foot_relative_sq[am]))*100),
         'contact_mismatch_all_pct':scale(mean(contact_mismatch[am]),100),
         'height_signed_cm':scale(mean(x),100),'height_positive_cm':scale(mean(np.maximum(x,0)),100),
         'height_mae_cm':scale(mean(np.abs(x)),100),'height_rmse_cm':float(np.sqrt(np.mean(x*x))*100) if len(x) else None,
         'over3_pct':scale(mean(x>.03),100),'under3_pct':scale(mean(x<-.03),100),
         'swing_contact_pct':scale(mean(contact[hm]),100),'com_relative_error_cm':scale(mean(com_error[sm]),100),
         'correct_support_pct':scale(mean(correct[sm]),100),'double_support_pct':scale(mean(count[sm]==2),100),
         'common_alive_frames':int((alive&sel[None,:]).sum()),'own_alive_frames':int((flags[...,2].all(-1)&sel[None,:]& (np.arange(n)[:,None]>=2)).sum())}
    pooled[l]=stats(np.ones(len(clipids),bool))
    pooled[l].update(successes=sum(r['successes'] for r in results[l]),trials=225)
    pooled[l]['completion_pct']=100*pooled[l]['successes']/225
    for i,clip in enumerate(clips):
        s=stats(clipids==i); rr=results[l][i]; assert rr['clip_id']==clip['clip_id']
        s.update(model=l,motion=Path(clip['motion_path']).name,clip_id=clip['clip_id'],successes=rr['successes'],trials=rr['trials'],completion_pct=100*rr['successes']/rr['trials'],
          lower_joint_rmse_deg=math.degrees(rr['fullbody_metrics']['lower_joint_rms_rad']),upper_joint_rmse_deg=math.degrees(rr['fullbody_metrics']['upper_joint_rms_rad']))
        per_motion.append(s)
keys=['height_signed_cm','height_positive_cm','height_mae_cm','height_rmse_cm','over3_pct','under3_pct','swing_contact_pct','com_relative_error_cm','correct_support_pct','double_support_pct','completion_pct','lower_joint_rmse_deg','upper_joint_rmse_deg','foot_root_relative_rmse_cm','contact_mismatch_all_pct']
macro={}; eligible={}
for l in labels:
    rows=[r for r in per_motion if r['model']==l]; macro[l]={}; eligible[l]={}
    for key in keys:
        values=[r[key] for r in rows if r[key] is not None]
        macro[l][key]=mean(values); eligible[l][key]=len(values)
    pooled[l]['lower_joint_rmse_deg']=None; pooled[l]['upper_joint_rmse_deg']=None
report=dict(models=models,macro=macro,pooled=pooled,eligible_motion_counts=eligible,per_motion=per_motion,
 notes=['45 motions, 5 trials/motion/model, 1125 trials total; seed42; all21 motion joint targets; frozen normalization.',
 'Primary aggregates are equal-motion means over applicable motions. Pooled frame-weighted values are separately supplied; missing single-support metrics are null, never zero.',
 'Height/contact subset: reference single support and swing sole >=2cm; all-reference-single-support subset for CoM/support. First40ms excluded. Common surviving frames across all5 policies.',
 'Joint RMSE comes from native fullbody evaluator over each policy surviving rollout; macro is mean of per-motion RMS. No pooled joint RMS is inferred from means.',
 'All evaluations use the same configured randomization distribution and seed. Mass/localCoM equality and reference timing are verified; not all runtime randomization state was recorded.',
 'One trained checkpoint per variant, one evaluation seed with5 trials. No multi-training-seed significance claim. S3 C uses750 updates, D/E500; A->C, B->D/E.',
 'No global root, world hand position, or global endpoint-error metrics in the delivered tables. All statistics here are native MJLab, not sim2sim.'])
(root/'comparison_relative.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'macro':macro,'pooled':pooled,'verification':verification},ensure_ascii=False,indent=2))
