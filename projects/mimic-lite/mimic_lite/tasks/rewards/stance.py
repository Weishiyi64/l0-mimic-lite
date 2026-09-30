"""Stage2.5 costs: non-positive outputs, positive configured weights."""
import re
import torch
from active_adaptation.envs.mdp.rewards.base import Reward

LOWER=r'.*_(hip_(pitch|roll|yaw)|knee|ankle_(pitch|roll))_joint'

def lower_indices(names):
    indices=[i for i,n in enumerate(names) if re.fullmatch(LOWER,n)]
    if len(indices)!=12:raise ValueError(f'Expected 12 lower-body joints, got {indices}')
    return indices

def velocity_cost(velocity):
    return -velocity.square().sum(-1,keepdim=True)

def target_rate_cost(current,previous,scales,dt):
    return -(((current-previous)*scales/dt).square().mean(-1,keepdim=True))

class stance_lower_velocity(Reward,namespace='mimic_lite'):
    """Negative sum of lower-joint squared velocities [rad²/s²]."""
    def __init__(self,env,weight,**kwargs):
        super().__init__(env,weight,**kwargs)
        self.asset=env.scene.articulations['robot']
        self.ids=lower_indices(self.asset.joint_names)
    def _compute(self):return velocity_cost(self.asset.data.joint_vel[:,self.ids])

class stance_lower_target_rate(Reward,namespace='mimic_lite'):
    """Negative mean squared raw position-target rate before delay/smoothing."""
    def __init__(self,env,weight,**kwargs):
        super().__init__(env,weight,**kwargs)
        self.action=env.input_managers['action']
        self.ids=lower_indices(self.action.joint_names)
        self.scales=self.action.action_scaling[self.ids]
        self.dt=float(env.step_dt)
    def _compute(self):
        buf=self.action.action_buf
        return target_rate_cost(buf[:,0,self.ids],buf[:,1,self.ids],self.scales,self.dt)
