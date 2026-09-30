"""CPU contract tests for held poses, joint selection and reward signs."""
import ast,json,re
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent
tree=ast.parse(Path('/workspace/l0_mimic-lite/projects/mimic-lite/mimic_lite/tasks/rewards/stance.py').read_text())
functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
scope={'torch':torch,'re':re,'LOWER':r'.*_(hip_(pitch|roll|yaw)|knee|ankle_(pitch|roll))_joint'}
exec(compile(ast.Module(body=functions,type_ignores=[]),'stance_rewards.py','exec'),scope)
manifest=json.loads((ROOT/'stance_data/manifest.json').read_text())
names=manifest['joint_names'];lower=scope['lower_indices'](names)
assert len(lower)==12 and len(set(lower))==12
shuffled=names[::-1];assert {shuffled[i] for i in scope['lower_indices'](shuffled)}==set(manifest['lower_joint_names'])
try:scope['lower_indices'](names[:-10]);raise AssertionError('missing joint not rejected')
except ValueError:pass
assert scope['velocity_cost'](torch.zeros(2,12)).eq(0).all()
assert scope['velocity_cost'](torch.ones(2,12)).eq(-12).all()
assert scope['target_rate_cost'](torch.ones(2,12)*.02,torch.zeros(2,12),torch.ones(12),.02).eq(-1).all()
assert scope['target_rate_cost'](torch.ones(2,12),torch.ones(2,12),torch.ones(12),.02).eq(0).all()
for file in manifest['files']:
    with np.load(ROOT/'stance_data'/file) as z:
        q=z['qpos'];assert np.isfinite(q).all() and q.shape[1]==28
        assert np.ptp(q[:,:7],axis=0).max()==0
        assert np.ptp(q[:,np.array(lower)+7],axis=0).max()==0
assert len(manifest['files'])==225 and len(manifest['poses'])==5
report={'status':'PASS','clips':225,'held_poses':5,'name_mapping':True,'reward_signs_and_units':True,'root_and_lower_reference_constant':True}
(ROOT/'records/cpu_tests.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
