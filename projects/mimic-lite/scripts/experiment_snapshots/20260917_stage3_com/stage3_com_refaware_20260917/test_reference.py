import json
from pathlib import Path
import numpy as np
import mujoco
import torch
from reference_fk import ReferenceFK,rotate,shaped_reward
model=mujoco.MjModel.from_xml_path('/workspace/l0_mimic-lite/projects/mimic-lite/mimic_lite/assets/l0_v2/xmls/l0_v2_sim2sim.xml')
qs=[]
for path in sorted(Path('/blender/motions').glob('*.npz')):
    with np.load(path) as z:
        q=z['qpos'];qs.extend(q[[0,len(q)//2,-1]])
q=np.array(qs,dtype=np.float32); assert q.shape[1]==model.nq
fk=ReferenceFK(model,'cpu');pos,quat=fk(torch.from_numpy(q))
ipos=rotate(quat,torch.tensor(model.body_ipos,dtype=torch.float32)[None].expand(len(q),-1,-1))+pos
data=mujoco.MjData(model); maxerr=0.
for i,row in enumerate(q):
    data.qpos[:]=row;mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
    maxerr=max(maxerr,float(np.abs(data.xpos-pos[i].numpy()).max()),float(np.abs(data.xipos-ipos[i].numpy()).max()))
assert maxerr<1e-5,maxerr
da=torch.tensor([[.0],[.03],[.08],[.15],[.08]])
dr=torch.tensor([[.0],[.0],[.08],[.08],[.08]])
same=torch.tensor([[True],[True],[True],[True],[False]])
r=shaped_reward(da,dr,same,.08,.01)
assert r[0]==1 and 0<r[1]<1 and r[2]==1 and 0<r[3]<1 and r[4]==0
assert torch.allclose(shaped_reward(da,torch.zeros_like(dr),torch.ones_like(same),.08,.01),torch.exp(-(da-.01).clamp_min(0).square()/.08**2))
report=dict(status='PASS',motion_frames=len(q),fk_max_error_m=maxerr,reference_match_full_reward=True,wrong_support_zero=True,reference_inside_reduces_to_original=True)
Path('/experiment/records/unit_tests.json').write_text(json.dumps(report,indent=2));print(report)
