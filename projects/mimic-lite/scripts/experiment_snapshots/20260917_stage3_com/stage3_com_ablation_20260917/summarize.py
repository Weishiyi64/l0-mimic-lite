"""Report final fixed-500-checkpoint metrics, not training return."""
from pathlib import Path
import json
import numpy as np

root=Path(__file__).resolve().parent
report={}
for label in ['com2','com0']:
    rows=json.loads((root/'blender'/label/'results.json').read_text())['clips']
    report[label]=dict(trials=sum(r['trials'] for r in rows),successes=sum(r['successes'] for r in rows),
        foot_rms_cm=100*float(np.mean([r['foot_endpoint_error_rms'] for r in rows])))
    report[label]['fullbody']={k:float(np.mean([r['fullbody_metrics'][k] for r in rows])) for k in rows[0]['fullbody_metrics']}
    report[label]['selected_motions']=[r for r in rows if 'yoga_24fps' in r.get('motion_path','')]

d={l:np.load(root/f'{l}_derived.npz') for l in ['com2','com0']}
clips=json.loads((root/'blender/com2/height_traces/clips.json').read_text())
yoga=next(i for i,r in enumerate(clips) if 'L0_yoga_24fps_' in r['motion_path'])
common=d['com2']['single']&d['com0']['single']
report['common_correct_support']={}
for panel,mask in [('all',common),('yoga',common&(d['com2']['clip_ids'][None,:]==yoga))]:
    mask=mask&d['com2']['correct']&d['com0']['correct']&(d['com2']['refdist']>.01)
    result=dict(samples=int(mask.sum()))
    for label in d:
        result[label]={k:float(d[label][k][mask].mean()*(100 if k in ['inward','root_inward','refdist','actdist'] else 1)) for k in ['inward','root_inward','refdist','actdist','refreward','actreward']}
    report['common_correct_support'][panel]=result
(root/'final_metrics.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
