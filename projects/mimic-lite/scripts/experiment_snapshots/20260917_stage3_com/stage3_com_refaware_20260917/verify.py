import json, math, sys
from pathlib import Path
import torch
OUT=Path('/experiment')
label,mode=sys.argv[1:]
iteration=2 if mode=='smoke' else 500
folder=OUT/f'runs/{mode}_{label}'
paths=list(folder.rglob(f'checkpoint_{iteration}.pt'))
assert len(paths)==1,paths
state=torch.load(paths[0],map_location='cpu',weights_only=False)
source=torch.load('/stage3-source/k16190jj_checkpoint_10000.pt',map_location='cpu',weights_only=False)
def finite(x):
    if isinstance(x,torch.Tensor): assert torch.isfinite(x).all()
    elif isinstance(x,dict):
        for v in x.values(): finite(v)
    elif isinstance(x,(list,tuple)):
        for v in x: finite(v)
finite(state['policy'])
assert all(torch.equal(v,source['policy']['vecnorms'][k]) for k,v in state['policy']['vecnorms'].items())
assert any(not torch.equal(v,source['policy']['actor'][k]) for k,v in state['policy']['actor'].items())
cfg=state['cfg']; weight={'com05':.5,'matched':2.,'refaware':2.}[label]
assert cfg.task.reward.loco.single_support_com.weight==weight
assert all(float(p[1])==weight for s in cfg.task.reward_weight_schedule if s.term=='single_support_com' for p in s.points)
assert cfg.task.reward.loco.swing_foot_contact.weight==2.0
assert cfg.task.reward.loco.swing_foot_height.weight==4.0
rows=[json.loads(l) for l in (folder/'metrics.jsonl').read_text().splitlines()]
assert len(rows)==iteration
assert all(math.isfinite(v) for r in rows for v in r.values() if isinstance(v,(int,float)))
report=dict(status='PASS',label=label,mode=mode,iterations=iteration,checkpoint=str(paths[0]),
    normalization_bitwise_unchanged=True,actor_updated=True,finite=True,com_weight=weight)
initial=list(folder.rglob('checkpoint_0.pt'))
assert len(initial)==1
initial=torch.load(initial[0],map_location='cpu',weights_only=False)
for group in ['actor','critic','vecnorms']:
    assert all(torch.equal(v,source['policy'][group][k]) for k,v in initial['policy'][group].items()),group
report['initial_actor_critic_norm_equal_source']=True
(OUT/f'records/{label}_{mode}_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
