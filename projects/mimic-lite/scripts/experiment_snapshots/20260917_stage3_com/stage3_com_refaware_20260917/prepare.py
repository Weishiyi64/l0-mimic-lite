import copy,json,hashlib
from pathlib import Path
from omegaconf import OmegaConf
out=Path('/experiment'); repo=Path('/workspace/l0_mimic-lite')
base=OmegaConf.load('/prior/inputs/com2.yaml'); configs={}
for label,weight,target in [('com05',.5,'mimic_lite.single_support_polygon_com_exp'),('matched',2.,'stage3_com.matched_polygon_com_exp'),('refaware',2.,'stage3_com.reference_compatible_polygon_com_exp')]:
    cfg=copy.deepcopy(base); OmegaConf.set_struct(cfg,False)
    cfg.task.reward.loco.single_support_com.weight=weight; cfg.task.reward.loco.single_support_com._target_=target
    for s in cfg.task.reward_weight_schedule:
        if s.term=='single_support_com':
            for p in s.points:p[1]=weight
    cfg.hydra.run.dir=f'/workspace/l0_mimic-lite/projects/mimic-lite/experiments/20260917_stage3_com_refaware/runs/train_{label}'
    cfg.wandb.name=f'stage3_com_{label}_500'; cfg.wandb.id=None
    assert cfg.total_iters==500 and cfg.task.num_envs==4096 and cfg.seed==42
    assert cfg.algo.freeze_vecnorm and cfg.algo.entropy_decay_end==1000
    assert cfg.task.reward.loco.swing_foot_height.weight==4 and cfg.task.reward.loco.swing_foot_contact.weight==2
    OmegaConf.save(cfg,out/f'inputs/{label}.yaml');configs[label]=OmegaConf.to_container(cfg,resolve=True)
def diff(a,b,p=''):
    if isinstance(a,dict):
        assert a.keys()==b.keys();return sum([diff(a[k],b[k],p+'.'+k) for k in a],[])
    if isinstance(a,list):
        assert len(a)==len(b);return sum([diff(x,y,p+f'[{i}]') for i,(x,y) in enumerate(zip(a,b))],[])
    return [] if a==b else [{'path':p,'old':a,'new':b}]
original=OmegaConf.to_container(base,resolve=True);differences={l:diff(original,c) for l,c in configs.items()}
for rows in differences.values():
    for row in rows:
        k=row['path'];assert k in ['.task.reward.loco.single_support_com.weight','.task.reward.loco.single_support_com._target_','.hydra.run.dir','.wandb.name'] or (k.startswith('.task.reward_weight_schedule[') and k.endswith('[1]')),row
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source=Path('/stage3-source/k16190jj_checkpoint_10000.pt');assert sha(source)=='b85469dba25d4fe66489f4dbda547d284fa18fb2a8ec3a67e3b30ca6423a7dca'
files=list((repo/'projects/mimic-lite/cfg').rglob('*.yaml'))+[repo/'projects/mimic-lite/mimic_lite/tasks/rewards/feet.py',repo/'projects/mimic-lite/mimic_lite_learning/ppo.py']
report=dict(source_sha256=sha(source),config_differences=differences,source_files={str(p.relative_to(repo)):sha(p) for p in files},motions={p.name:sha(p) for p in sorted(Path('/blender/motions').glob('*.npz'))})
assert len(report['motions'])==45
(out/'records/preflight.json').write_text(json.dumps(report,indent=2));print('PREFLIGHT PASS',differences)
