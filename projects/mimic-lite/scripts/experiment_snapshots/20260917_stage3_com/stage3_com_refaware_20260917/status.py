import json
from pathlib import Path
root=Path(__file__).resolve().parent
result={}
for label in ['com05','matched','refaware']:
    d={'smoke_pass':(root/f'records/{label}_smoke_verification.json').exists(),'formal_started':(root/f'runs/train_{label}').exists()}
    log=root/f'runs/train_{label}/metrics.jsonl'
    if log.exists():
        lines=log.read_text().splitlines();d['completed_updates']=len(lines)
        if lines:
            try:d['last_metrics']=json.loads(lines[-1])
            except json.JSONDecodeError:pass
    d['evals']={str(i):(root/f'blender/{label}_{i}/results.json').exists() for i in [250,500]}
    f=root/f'records/{label}_exit.txt'
    if f.exists():d['last_exit']=f.read_text()
    result[label]=d
print(json.dumps(result,indent=2))
