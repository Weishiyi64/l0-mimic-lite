import hashlib,json,shutil
from pathlib import Path
from omegaconf import OmegaConf
out=Path('/experiment')
prior=Path('/prior-height')
configs=[OmegaConf.load(p) for p in [prior/'video_runs/new_yoga/config.yaml',out/'video_runs/com2_yoga/config.yaml',out/'video_runs/com0_yoga/config.yaml']]
keys=['task','algo','seed','headless','app','render_seconds','camera_follow','export_policy']
for k in keys:
    values=[OmegaConf.to_container(c[k],resolve=True) if OmegaConf.is_config(c[k]) else c[k] for c in configs]
    assert values[0]==values[1]==values[2],f'Yoga video configuration mismatch: {k}'
source=prior/'videos/new_yoga.mp4'
target=out/'videos/previous_stage3_yoga.mp4'
assert not target.exists()
shutil.copy2(source,target)
report=dict(status='PASS',previous_run='giafcizf',checkpoint=500,
    reused_yoga_source=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    matched_config_sections=keys,chars_motion='charston_HandsDown_direct_ocp.npz',
    side_by_side='left: previous Stage3 giafcizf/500; right: new ablation com2 or com0 /500')
(out/'records/video_comparison_preflight.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
