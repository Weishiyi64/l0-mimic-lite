"""Exercise the actual command methods with lightweight parent/simulator stubs."""
import ast
from pathlib import Path
import torch

source = Path('/workspace/l0_mimic-lite/projects/mimic-lite/mimic_lite/tasks/command.py')
tree = ast.parse(source.read_text())
node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'HybridRandomJointTracking')
methods = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in
           ('sample_init', '_refresh_future_buffers', 'step')]
class Parent:
    def sample_init(self, env_ids, reset_td=None): pass
    def step(self): pass
    def _refresh_future_buffers(self):
        self.ref_joint_pos_future_.fill_(7)
        self.ref_joint_vel_future_.fill_(8)
class Asset:
    def write_joint_state_to_sim(self, q, v, joint_ids, env_ids):
        self.ids = env_ids.clone()

scope = {'torch': torch, 'Parent': Parent, 'TensorDictBase': object}
cls = ast.ClassDef(name='Command', bases=[ast.Name(id='Parent', ctx=ast.Load())],
                   keywords=[], body=methods, decorator_list=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), '<actual command>', 'exec'), scope)
c = scope['Command'](); n = 8192
c.device='cpu'; c.use_motion_upper_body=True; c.upper_motion_probability=.5
c.upper_motion_mask=torch.ones(n,dtype=torch.bool);c.upper_mode_draws=torch.zeros(2,dtype=torch.long)
c.asset=Asset();c.random_joint_indices_asset=list(range(12,21));c.random_joint_indices_tracking=list(range(12,21))
c._ensure_evaluation_curriculum=lambda:None
c._sample_random_targets=lambda k:torch.zeros(k,9)
c._reset_random_trajectory=lambda ids,start:None
c._refresh_hybrid_upper_body_obs=lambda:None
c._advance_random_trajectory=lambda:None
c._evaluate_random_trajectory=lambda:(torch.ones(n,8,9),torch.ones(n,8,9)*2)
c.ref_joint_pos_future_=torch.zeros(n,8,21);c.ref_joint_vel_future_=torch.zeros(n,8,21)
torch.manual_seed(42)
c.sample_init(torch.arange(n))
assert .48 < c.upper_motion_mask.float().mean() < .52
assert torch.equal(c.asset.ids,torch.where(~c.upper_motion_mask)[0])
before=c.upper_motion_mask.clone()
for _ in range(4): c.step();c._refresh_future_buffers()
assert torch.equal(before,c.upper_motion_mask)
assert (c.ref_joint_pos_future_[:,:,:12]==7).all()
assert (c.ref_joint_pos_future_[before,:,12:]==7).all()
assert (c.ref_joint_pos_future_[~before,:,12:]==1).all()
assert (c.ref_joint_vel_future_[~before,:,12:]==2).all()
c.sample_init(torch.arange(16))
assert torch.equal(before[16:],c.upper_motion_mask[16:])
for probability in (0.,1.):
    c.upper_motion_probability=probability;c.sample_init(torch.arange(n));c._refresh_future_buffers()
    assert c.upper_motion_mask.eq(bool(probability)).all()
print('PASS mixed upper: ratio, episode persistence, partial reset, position/velocity, unchanged lower reference, endpoint modes')
