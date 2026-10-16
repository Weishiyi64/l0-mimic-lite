"""Validate V5 mapping and clipping without requiring an Isaac Sim GUI.
Checks configuration expressions and runs actual clipping method on CPU tensors.
This does not instantiate Isaac Lab or exercise CUDA graphs/PhysX.
"""
import ast
import json
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import l0_constants as c
from motor_tn import interpolate_tn_limit, validate_tn_curve

# Expected ratings are independent of the editable model specification table.
expected={'PA35-10-8':(2.4,570,0.0005568,6),'RS06':(36,480,0.012,4),
          '4310-10-40':(24.5,82,0.02176,4),'4310-10-20.25':(12.37,150,0.00345,2),
          'PJ2S-48XX22A':(22,160,0.0078,5)}
for model,(effort,rpm,armature,count) in expected.items():
    spec=c.MOTOR_SPECS[model]
    assert spec['effort']==effort and spec['rpm']==rpm and spec['armature']==armature
    assert math.isclose(spec['velocity'],rpm*2*math.pi/60,rel_tol=1e-14)
    assert list(c.JOINT_MOTORS.values()).count(model)==count
assert len(c.JOINT_MOTORS)==21

# Evaluate exactly the configured helper and actuator entries, using a plain
# config container instead of importing Isaac Lab's simulation dependencies.
tree=ast.parse((ROOT/'l0.py').read_text())
helper=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_v5_motor')
builder=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_make_l0_cfg')
constructor=next(n.value for n in builder.body if isinstance(n,ast.Return))
actuators=next(k.value for k in constructor.keywords if k.arg=='actuators')
namespace=dict(vars(c));namespace['L0TnMotorActuatorCfg']=lambda **kw:SimpleNamespace(**kw)
exec(compile(ast.Module(body=[helper],type_ignores=[]),'l0.py','exec'),namespace)
for compatible in (True,False):
    local=dict(namespace,
        arm_stiffness=c.WBC_STIFFNESS_ARM if compatible else 0.,
        arm_damping=c.WBC_DAMPING_ARM if compatible else 0.,
        neck_stiffness=c.WBC_STIFFNESS_NECK if compatible else 0.,
        neck_damping=c.WBC_DAMPING_NECK if compatible else 0.)
    groups=eval(compile(ast.Expression(actuators),'l0.py','eval'),local)
    for joint,model in c.JOINT_MOTORS.items():
        matches=[cfg for cfg in groups.values() if any(re.fullmatch(pattern,joint) for pattern in cfg.joint_names_expr)]
        assert len(matches)==1,(joint,len(matches))
        cfg=matches[0];spec=c.MOTOR_SPECS[model]
        for key,target in [('effort_limit','effort'),('effort_limit_sim','effort'),('velocity_limit','velocity'),('velocity_limit_sim','velocity'),('armature','armature')]:
            assert getattr(cfg,key)==spec[target],(joint,key)
        curve=c.MOTOR_TN_TABLES.get(model,{})
        assert cfg.tn_speed==curve.get('speed',()) and cfg.tn_torque==curve.get('torque',())
        if 'shoulder' in joint or 'elbow' in joint:
            assert cfg.stiffness==(c.WBC_STIFFNESS_ARM if compatible else 0.)
            assert cfg.damping==(c.WBC_DAMPING_ARM if compatible else 0.)
        elif 'neck' in joint:
            assert cfg.stiffness==(c.WBC_STIFFNESS_NECK if compatible else 0.)
            assert cfg.damping==(c.WBC_DAMPING_NECK if compatible else 0.)

# Execute the real clipping method without importing the Isaac GUI stack.
tree=ast.parse((ROOT/'tn_actuator.py').read_text())
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='L0TnMotorActuator')
method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_clip_effort_eager')
namespace={'torch':torch,'interpolate_tn_limit':interpolate_tn_limit}
exec(compile(ast.Module(body=[method],type_ignores=[]),'tn_actuator.py','exec'),namespace)
for model,spec in c.MOTOR_SPECS.items():
    curve=c.MOTOR_TN_TABLES[model];validate_tn_curve(curve['speed'],curve['torque'])
    x=torch.tensor(curve['speed'],dtype=torch.float64);y=torch.tensor(curve['torque'],dtype=torch.float64)
    interior=x[x<x[-1]];expected=y[:len(interior)]
    assert torch.allclose(interpolate_tn_limit(interior,x,y),expected)
    mids=(interior[:-1]+interior[1:])/2
    assert torch.allclose(interpolate_tn_limit(mids,x,y),(expected[:-1]+expected[1:])/2)
    boundary=torch.tensor([float(x[-1])-1e-8,float(x[-1]),float(x[-1])+1e-8],dtype=torch.float64)
    assert torch.isfinite(interpolate_tn_limit(boundary,x,y)).all()
    assert torch.equal(interpolate_tn_limit(boundary,x,y)[1:],torch.zeros(2,dtype=torch.float64))
    speeds=torch.linspace(0,float(x[-1])*1.1,1000,dtype=torch.float64)
    values=interpolate_tn_limit(speeds,x,y)
    assert torch.allclose(values,interpolate_tn_limit(-speeds,x,y))
    assert (values>=0).all() and (values[1:]<=values[:-1]+1e-8).all()
    obj=SimpleNamespace(_joint_vel=speeds,_tn_speed=x,_tn_torque=y,
        effort_limit=torch.full_like(speeds,spec['effort']),
        _tn_torque_scale=torch.ones_like(speeds),_motor_strength=torch.ones_like(speeds))
    actual=namespace['_clip_effort_eager'](obj,torch.full_like(speeds,1000.))
    assert torch.allclose(actual,torch.minimum(values,obj.effort_limit))
    assert torch.allclose(namespace['_clip_effort_eager'](obj,torch.full_like(speeds,-1000.)),-actual)
curve=c.MOTOR_TN_TABLES['4310-10-40']
x=torch.tensor(curve['speed'],dtype=torch.float64);y=torch.tensor(curve['torque'],dtype=torch.float64)
q=torch.tensor([0.,25.,50.,55.,57.5,60.,82.],dtype=torch.float64)*2*math.pi/60
assert torch.allclose(interpolate_tn_limit(q,x,y),torch.tensor([24.5,24.5,24.5,24.5,22.6,20.7,0.],dtype=torch.float64))
metadata=c.get_l0_leg_deploy_metadata()
assert len(metadata['action_scale'])==12 and all(v>0 for v in metadata['action_scale'])
result={'status':'passed','joint_count':21,'actuator_groups':len(groups),
        'checks':['user ratings and motor counts','one actuator per joint','effort/velocity model and solver limits',
                  'output-shaft armature','WBC-compatible upper-body PD and explicit V5 zero-PD rollback',
                  'correct model TN selection','CPU curve interpolation, vertical endpoints, symmetry, torque caps and 55-rpm plateau','leg deployment metadata'],
        'not_tested':['Isaac Lab runtime/PhysX','CUDA graphs','image digitization beyond raster precision']}
(ROOT/'reports').mkdir(exist_ok=True)
(ROOT/'reports/motor_config_check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
