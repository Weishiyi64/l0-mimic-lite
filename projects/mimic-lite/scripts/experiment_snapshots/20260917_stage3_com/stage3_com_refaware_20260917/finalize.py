import json,hashlib
from pathlib import Path
root=Path('/experiment');repo=Path('/workspace/l0_mimic-lite')
report=json.loads((root/'records/preflight.json').read_text())
for name,sha in report['source_files'].items():
    assert hashlib.sha256((repo/name).read_bytes()).hexdigest()==sha,name
for label in ['com05','matched','refaware']:
    assert (root/f'records/{label}_train_verification.json').exists()
    for iteration in [250,500]:assert (root/f'blender/{label}_{iteration}/results.json').exists()
for label,source in [('control2','com2'),('control0','com0')]:
    target=root/'blender'/label
    if not target.exists():target.symlink_to(Path('/prior/blender')/source,target_is_directory=True)
(root/'records/isolation_final.json').write_text(json.dumps(dict(status='PASS',source_files_unchanged=len(report['source_files']),evals=6),indent=2))
print('ISOLATION PASS')
