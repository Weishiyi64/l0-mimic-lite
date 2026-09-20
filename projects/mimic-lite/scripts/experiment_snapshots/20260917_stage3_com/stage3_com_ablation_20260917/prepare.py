import copy
import hashlib
import json
from pathlib import Path
from omegaconf import OmegaConf

ROOT=Path('/workspace/l0_mimic-lite')
OUT=Path('/experiment')
CE=ROOT/'projects/mimic-lite/experiments/20260917_stage3_com_ablation'
BASE=Path('/previous_inputs/finetune.yaml')
source=Path('/stage3-source/k16190jj_checkpoint_10000.pt')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(source)=='b85469dba25d4fe66489f4dbda547d284fa18fb2a8ec3a67e3b30ca6423a7dca'
(OUT/'inputs').mkdir(exist_ok=True)
(OUT/'records').mkdir(exist_ok=True)
base=OmegaConf.load(BASE)
configs={}
for label,weight in [('com2',2.0),('com0',0.0)]:
    cfg=copy.deepcopy(base)
    OmegaConf.set_struct(cfg,False)
    cfg.total_iters=500
    cfg.task.num_envs=4096
    cfg.checkpoint_interval=250
    cfg.upload_interval=250
    cfg.seed=42
    cfg.checkpoint_path=str(source)
    cfg.checkpoint_load_mode='transfer'
    cfg.wandb.id=None
    cfg.wandb.mode='offline'
    cfg.wandb.name=f'stage3_blender_com_ablation_{label}_500'
    cfg.hydra.run.dir=str(CE/f'runs/train_{label}')
    cfg.task.reward.loco.single_support_com.weight=weight
    selected=[s for s in cfg.task.reward_weight_schedule if s.group=='loco' and s.term=='single_support_com']
    assert len(selected)==1
    for point in selected[0].points:
        point[1]=weight
    assert cfg.task.reward.loco.swing_foot_height.weight==4.0
    assert cfg.task.reward.loco.swing_foot_contact.weight==2.0
    assert cfg.task.command.use_motion_upper_body and cfg.algo.freeze_vecnorm
    assert not cfg.algo.pace_enabled and not cfg.algo.star_enabled
    assert cfg.algo.entropy_decay_end==1000  # preserve original Stage3 schedule
    OmegaConf.save(cfg,OUT/f'inputs/{label}.yaml')
    configs[label]=OmegaConf.to_container(cfg,resolve=True)

def differences(a,b,p=''):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return sum([differences(a[k],b[k],p+'.'+k) for k in a],[])
    if isinstance(a,list):
        assert len(a)==len(b)
        return sum([differences(x,y,p+f'[{i}]') for i,(x,y) in enumerate(zip(a,b))],[])
    return [] if a==b else [dict(path=p,com2=a,com0=b)]
diff=differences(configs['com2'],configs['com0'])
allowed={'.task.reward.loco.single_support_com.weight','.wandb.name','.hydra.run.dir'}
idx=next(i for i,s in enumerate(base.task.reward_weight_schedule) if s.term=='single_support_com')
allowed|={f'.task.reward_weight_schedule[{idx}].points[{j}][1]' for j in range(len(base.task.reward_weight_schedule[idx].points))}
assert {d['path'] for d in diff}==allowed,diff
paths=list((ROOT/'projects/mimic-lite/cfg').rglob('*.yaml'))
paths += [ROOT/p for p in ['projects/mimic-lite/mimic_lite/tasks/rewards/feet.py','projects/mimic-lite/mimic_lite_learning/ppo.py','projects/mimic-lite/scripts/train.py','projects/mimic-lite/scripts/stratify_l0_motions.py']]
report=dict(status='PASS',source_sha256=sha(source),seed=42,iterations=500,envs=4096,
    config_differences=diff,entropy_schedule='original 1000-update schedule, stop at 500',
    source_files={str(p.relative_to(ROOT)):sha(p) for p in paths},
    motions={p.name:sha(p) for p in sorted(Path('/stage3-source/blender/motions').glob('*.npz'))})
assert len(report['motions'])==45
(OUT/'records/preflight.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ['source_files','motions']},indent=2))
