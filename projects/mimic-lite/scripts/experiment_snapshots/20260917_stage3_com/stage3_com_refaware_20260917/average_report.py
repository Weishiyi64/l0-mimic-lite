import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent;d=json.loads((root/'comparison_relative.json').read_text(encoding='utf-8'))
groups={}
for group in ['all45','dynamic3']:
    groups[group]={}
    for label in d['models']:
        rows=[r for r in d['per_motion'] if r['model']==label and (group=='all45' or 'huanhu' in r['motion'] or 'kick_ball' in r['motion'])]
        groups[group][label]={k:float(np.mean([r[k] for r in rows if r[k] is not None])) if any(r[k] is not None for r in rows) else None for k in d['macro'][label]}
report=dict(models=d['models'],groups=groups,notes=d['notes'])
(root/'grouped_averages.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
text=['# Stage3 CoM optimization: average metrics','', 'Columns include historical weight2/weight0 controls and 250/500 checkpoints of three new branches.','']
for group,values in groups.items():
    labels=list(values);text+=['## '+group,'','| Metric | '+' | '.join(labels)+' |','|---|'+'---:|'*len(labels)]
    for key in next(iter(values.values())):
        text.append('| '+key+' | '+' | '.join('—' if values[l][key] is None else f'{values[l][key]:.4f}' for l in labels)+' |')
text+=['','Dynamic3 single-support metrics only apply to kick_ball; huanhu clips have no reference single support.']
(root/'average_report.md').write_text('\n'.join(text),encoding='utf-8');print('AVERAGES READY')
