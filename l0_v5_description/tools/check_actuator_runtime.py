"""Isolated eager/CUDA actuator regression; does not run Isaac/PhysX.
Uses actual actuator methods and the installed Legged Lab delay buffer, with
an adapter implementing the IdealPD compute equation (no simulator objects).
"""
import ast
from collections.abc import Sequence
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from l0_constants import MOTOR_TN_TABLES,MOTOR_SPECS
from motor_tn import interpolate_tn_limit,validate_tn_curve
path=Path('/home/luvbot/sru/local_planner/legged_lab/l0_command_delay.py')
spec=importlib.util.spec_from_file_location('delay',path);delay=importlib.util.module_from_spec(spec);spec.loader.exec_module(delay)
class BaseAdapter:
    def __init__(self,cfg,device):
        self.cfg=cfg;self._device=device
        self.computed_effort=torch.zeros((3,2),device=device);self.applied_effort=torch.zeros_like(self.computed_effort)
        self.effort_limit=torch.full_like(self.computed_effort,cfg.effort)
        self.stiffness=4.;self.damping=.3
    def reset(self,env_ids=None):pass
    def compute(self,action,pos,vel):
        self.computed_effort=self.stiffness*(action.joint_positions-pos)+self.damping*(action.joint_velocities-vel)+action.joint_efforts
        self.applied_effort=self._clip_effort(self.computed_effort)
        action.joint_positions=None;action.joint_velocities=None;action.joint_efforts=self.applied_effort
        return action
code=ast.parse((ROOT/'tn_actuator.py').read_text())
cls=next(n for n in code.body if isinstance(n,ast.ClassDef) and n.name=='L0TnMotorActuator')
ns={'torch':torch,'os':os,'Sequence':Sequence,'IdealPDActuator':BaseAdapter,
    'ArticulationActions':SimpleNamespace,'L0CommandDelayBuffer':delay.L0CommandDelayBuffer,
    'interpolate_tn_limit':interpolate_tn_limit,'validate_tn_curve':validate_tn_curve}
exec(compile(ast.Module(body=[cls],type_ignores=[]),'tn_actuator.py','exec'),ns)
Actuator=ns['L0TnMotorActuator'];device='cuda' if torch.cuda.is_available() else 'cpu';torch.manual_seed(17)
max_error=0.;runs=[]
for name,curve in MOTOR_TN_TABLES.items():
    cfg=SimpleNamespace(tn_speed=curve['speed'],tn_torque=curve['torque'],effort=MOTOR_SPECS[name]['effort'],
        min_delay=0,max_delay=5,tn_torque_scale_range=(.8,1.1),motor_strength_range=(.8,1.2))
    os.environ['L0_MOTOR_CUDA_GRAPH']='0';os.environ['L0_TN_CUDA_GRAPH']='0';eager=Actuator(cfg,device)
    modes=['motor','tn'] if device=='cuda' else ['eager']
    for mode in modes:
        os.environ['L0_MOTOR_CUDA_GRAPH']='1' if mode=='motor' else '0';os.environ['L0_TN_CUDA_GRAPH']='1' if mode=='tn' else '0'
        test=Actuator(cfg,device)
        for a in [eager,test]:
            a._command_delay.reset(torch.tensor([0,2,5],device=device),slice(None))
            a._tn_torque_scale.copy_(torch.tensor([[.8,1.1],[1.,.9],[1.1,.8]],device=device))
            a._motor_strength.fill_(1.2)
        for step in range(24):
            if step==12:
                for a in [eager,test]:a._command_delay.reset(torch.tensor([3],device=device),[1])
            values=[torch.randn((3,2),device=device) for _ in range(5)]
            values[2]*=100;values[4]*=curve['speed'][-1]
            outputs=[]
            for a in [eager,test]:
                action=SimpleNamespace(joint_positions=values[0].clone(),joint_velocities=values[1].clone(),joint_efforts=values[2].clone())
                outputs.append(a.compute(action,values[3],values[4]).joint_efforts.clone())
            error=float((outputs[0]-outputs[1]).abs().max());max_error=max(max_error,error)
            assert torch.allclose(*outputs,atol=2e-5,rtol=2e-5),(name,mode,step,error)
            assert torch.isfinite(outputs[1]).all() and (outputs[1].abs()<=cfg.effort+1e-5).all()
        runs.append({'motor':name,'mode':mode,'steps':24,'partial_reset':True})
result={'status':'passed','device':device,'max_torque_difference':max_error,'runs':runs,
 'scope':'Actual actuator/delay/TN methods with IdealPD equation adapter; not Isaac Lab/PhysX runtime or articulation-wide CUDA graph.'}
(ROOT/'reports').mkdir(exist_ok=True);(ROOT/'reports/actuator_runtime_check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
