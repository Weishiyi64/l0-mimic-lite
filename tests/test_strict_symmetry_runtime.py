"""GPU validation of the actual randomized model and physical AMP features."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
import src.tasks
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
from src.assets.robots.luvbotic_l0.l0_constants import get_symmetric_spec
from src.tasks.amp_loco.mdp.strict_symmetry import configure_strict_symmetry, _pairs
from src.tasks.amp_loco.mdp.mixed_contacts import configure_foot_contact_training
from rsl_rl.utils.l0_amp_symmetry import amp_mirror_map
from mjlab.utils.lab_api.math import quat_from_euler_xyz


import os
import unittest

@unittest.skipUnless(os.getenv("L0_GPU_TESTS") == "1", "Set L0_GPU_TESTS=1 for MJWarp runtime checks")
class StrictRuntimeTest(unittest.TestCase):
    def test_runtime(self):
        torch.set_num_threads(1)
        cfg=load_env_cfg('l0_flat_amp')
        cfg.scene.num_envs=16
        env=ManagerBasedRlEnv(cfg,device='cuda:0')
        r=env.scene['robot']; l,rr,s=_pairs(r)
        report={}
        for reset in range(3):
            env.reset()
            for f in ('dof_armature','dof_frictionloss'):
                t=getattr(env.sim.model,f); adr=r.data.indexing.joint_v_adr
                torch.testing.assert_close(t[:,adr[rr]],t[:,adr[l]],atol=0,rtol=0)
            t=env.sim.model.qpos0;adr=r.data.indexing.joint_q_adr
            torch.testing.assert_close(t[:,adr[rr]],t[:,adr[l]]*s,atol=0,rtol=0)
            torch.testing.assert_close(r.data.encoder_bias[:,rr],r.data.encoder_bias[:,l]*s,atol=0,rtol=0)
            tn_speed_scales = []
            for a in r.actuators:
                a=a.base_actuator
                for f in ('stiffness','damping','_tn_torque_scale','_tn_speed_scale','_motor_strength'):
                    t=getattr(a,f)
                    torch.testing.assert_close(t[:,0],t[:,1],atol=0,rtol=0)
                tn_speed_scales.append(a._tn_speed_scale[:, 0])
            tn_speed_scales = torch.stack(tn_speed_scales, dim=1)
            torch.testing.assert_close(
                tn_speed_scales,
                tn_speed_scales[:, :1].expand_as(tn_speed_scales),
                atol=0,
                rtol=0,
            )
            assert (tn_speed_scales >= 33.0 / 48.0).all()
            assert (tn_speed_scales <= 42.0 / 48.0).all()
            for _ in range(3): env.step(torch.randn(16,12,device='cuda:0'))
        report['randomized_physics_motor_encoder_and_voltage']='exact after 3 resets'
        # Directly check the real AMP observation reflection, not only a synthetic map.
        # Use paired states with origins removed; copy per-world qpos0 so kinematic
        # reference angles are identical in the pair as well as symmetric within each.
        env.sim.model.qpos0[1::2] = env.sim.model.qpos0[::2]
        pos = r.data.default_root_state[:,:7].clone()
        pos[:,:3] += env.scene.env_origins
        pos[:,2] = 1.
        angles = torch.randn(8,3,device='cuda:0')*.15
        pos[::2,3:7] = quat_from_euler_xyz(*angles.T)
        pos[1::2,3:7] = pos[::2,3:7]*torch.tensor([1.,-1.,1.,-1.],device='cuda:0')
        r.write_root_link_pose_to_sim(pos)
        vel=torch.randn(16,6,device='cuda:0')*.2
        vel[1::2]=vel[::2]*torch.tensor([1.,-1.,1.,-1.,1.,-1.],device='cuda:0')
        r.write_root_link_velocity_to_sim(vel)
        q=r.data.default_joint_pos.clone()+torch.randn_like(r.data.default_joint_pos)*.1
        v=torch.randn_like(q)*.2
        idx=torch.arange(12,device='cuda:0'); idx[l]=torch.tensor(rr,device='cuda:0'); idx[rr]=torch.tensor(l,device='cuda:0')
        sign=torch.ones(12,device='cuda:0');sign[l]=s;sign[rr]=s
        q[1::2]=q[::2][:,idx]*sign;v[1::2]=v[::2][:,idx]*sign
        r.write_joint_state_to_sim(q,v)
        env.sim.forward();env.scene.update(env.step_dt)
        frames=torch.cat([t.func(env,**t.params) for t in env.observation_manager._group_obs_term_cfgs['amp']],dim=-1)
        mi,ms=amp_mirror_map('cuda:0')
        err=(frames[1::2]-frames[::2][:,mi]*ms).abs()
        report['physical_amp_mirror_max_abs_error']=err.max().item()
        report['physical_amp_mirror_worst_column']=err.max(0).values.argmax().item()
        torch.testing.assert_close(frames[1::2],frames[::2][:,mi]*ms,atol=2e-5,rtol=2e-5)
        foot_names=cfg.events['foot_friction'].params['asset_cfg'].geom_names
        foot_ids=[env.sim.mj_model.geom('robot/'+n).id for n in foot_names]
        report['feet_condim']={n:int(env.sim.mj_model.geom_condim[i]) for n,i in zip(foot_names,foot_ids)}
        assert set(report['feet_condim'].values()) == {3}
        friction=env.sim.model.geom_friction[:,foot_ids,0]
        torch.testing.assert_close(friction,friction[:,:1].expand_as(friction),atol=0,rtol=0)
        assert (friction>=.2).all() and (friction<=1.2).all()
        report['foot_friction_range_observed']=[friction.min().item(),friction.max().item()]
        base=env.sim.mj_model.body('robot/base_link').id
        assert (env.sim.model.body_ipos[:,base,1].abs()<1e-10).all()
        report['base_com_y']='exact zero'
        from src.assets.robots.luvbotic_l0.l0_constants import L0_ACTION_SCALE
        for name,value in L0_ACTION_SCALE.items():
            if 'left_' in name: assert value==L0_ACTION_SCALE[name.replace('left_','right_')]
        report['action_scale']='paired'

        print('AUDIT_REPORT='+json.dumps(report))
        env.close()

if __name__ == "__main__": unittest.main()
