import json
from pathlib import Path
import torch
root=Path('/experiment')
states={}
for label in ['com2','com0']:
    paths=list((root/f'runs/train_{label}').rglob('checkpoint_0.pt'))
    assert len(paths)==1,paths
    states[label]=torch.load(paths[0],map_location='cpu',weights_only=False)
source=torch.load('/stage3-source/k16190jj_checkpoint_10000.pt',map_location='cpu',weights_only=False)
report={}
for group in ['actor','critic','vecnorms']:
    a,b=states['com2']['policy'][group],states['com0']['policy'][group]
    assert a.keys()==b.keys()
    assert all(torch.equal(v,b[k]) for k,v in a.items())
    assert all(torch.equal(v,source['policy'][group][k]) for k,v in a.items())
    report[group]='bitwise identical between variants and Stage2 source'
(root/'records/initial_state_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
