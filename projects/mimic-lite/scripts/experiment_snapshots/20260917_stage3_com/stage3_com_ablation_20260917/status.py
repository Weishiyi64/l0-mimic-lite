import datetime,json,math,statistics,sys
from pathlib import Path
root=Path('/data/home/zsj/stage3_com_ablation_20260917')
report={'observed_at':datetime.datetime.now().astimezone().isoformat(),'variants':{}}
for label in ['com2','com0']:
    rows=[]
    file=root/f'runs/train_{label}/metrics.jsonl'
    if file.exists():
        for line in file.read_text().splitlines():
            try: rows.append(json.loads(line))
            except json.JSONDecodeError: pass
    runs=list((root/f'runs/train_{label}/wandb').glob('offline-run-*'))
    last=rows[-1] if rows else {}
    times=[r['performance/iter_time'] for r in rows[-20:] if 'performance/iter_time' in r]
    end=root/f'records/{label}_exit.txt'
    report['variants'][label]=dict(iterations=len(rows),run_id=runs[0].name.rsplit('-',1)[-1] if len(runs)==1 else None,
        recent_seconds_per_iteration=statistics.mean(times) if times else None,
        all_numeric_finite=all(math.isfinite(v) for r in rows for v in r.values() if isinstance(v,(int,float))),
        actor_kl=last.get('actor/kl'),actor_lr=last.get('actor/lr'),
        com_metrics={k:v for k,v in last.items() if 'single_support_com' in k},
        exit=end.read_text() if end.exists() else None,
        evaluation_done=(root/f'blender/{label}/results.json').exists())
(root/'records/status.json').write_text(json.dumps(report,indent=2))
if '--compact' in sys.argv:
    print(report['observed_at'])
    for label,s in report['variants'].items():
        print(label, s['run_id'], f"{s['iterations']}/500", 'sec/iter=',s['recent_seconds_per_iteration'],
              'finite=',s['all_numeric_finite'],'eval=',s['evaluation_done'],'exit=',s['exit'])
else:
    print(json.dumps(report,indent=2))
