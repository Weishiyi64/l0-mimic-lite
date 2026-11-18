from types import SimpleNamespace as NS
import math
import torch
import src.tasks
from mjlab.tasks.registry import load_env_cfg
from src.tasks.amp_loco.mdp.stationary_pose_ablation import configure_turn_stop_experiment, turning_foot_relative_yaw_l2, stationary_reference_pose_l2


def test_experiment_configurations():
  for variant in ('delay05', 'turn-foot-yaw', 'reference-pose'):
    cfg = load_env_cfg('l0_flat_amp')
    configure_turn_stop_experiment(cfg, variant)
    assert cfg.rewards['stationary_foot_yaw_alignment'].weight == -5
    assert cfg.rewards['stationary_hip_yaw_zero'].weight == -1
    if variant == 'delay05':
      assert all(cfg.rewards[n].params['activation_delay_s'] == .5 for n in ('stationary_joint_velocity', 'stationary_base_velocity'))
    if variant == 'turn-foot-yaw':
      assert cfg.rewards['turning_foot_relative_yaw'].weight == -1
    if variant == 'reference-pose':
      assert not any(n in cfg.rewards for n in ('stationary_joint_velocity', 'stationary_base_velocity', 'stationary_foot_fore_aft_distance'))
      assert cfg.rewards['stationary_reference_pose'].weight == -10
      assert cfg.rewards['stationary_reference_pose'].params['activation_delay_s'] == 1


def test_turn_yaw_relative_wrapped_and_gated():
  angles = torch.tensor([[math.pi-.1, -math.pi+.2]] * 3)
  feet = torch.zeros(3, 2, 4); feet[:,:,0] = torch.cos(angles/2); feet[:,:,3] = torch.sin(angles/2)
  base = torch.tensor([[0., 0., 0., 1.]]).repeat(3, 1)
  cmd = torch.tensor([[0., 0., 1.], [0., 0., 0.], [.2, 0., 1.]])
  env = NS(scene={'robot': NS(data=NS(body_link_quat_w=feet, root_link_quat_w=base))}, command_manager=NS(get_command=lambda _: cmd))
  torch.testing.assert_close(turning_foot_relative_yaw_l2(env, NS(name='robot', body_ids=[0,1])), torch.tensor([.05, 0., 0.]), atol=1e-6, rtol=1e-5)


def test_reference_pose_delay_and_components():
  data=NS(joint_pos=torch.tensor([[.2, .4], [.2, .4]]), projected_gravity_b=torch.tensor([[0.,0.,-1.]]*2), root_link_pos_w=torch.tensor([[0.,0.,.5]]*2))
  class Scene:
    env_origins = torch.zeros(2, 3)
    def __getitem__(self, key): return NS(data=data)
  scene = Scene()
  env=NS(scene=scene, command_manager=NS(get_command=lambda _:torch.zeros(2,3), get_term=lambda _:NS(stationary_time=torch.tensor([.9,1.]))))
  val=stationary_reference_pose_l2(env, NS(name='robot',joint_ids=[0,1]), (0.,0.), (0.,0.,-1.), .4)
  torch.testing.assert_close(val, torch.tensor([0., .21]))
