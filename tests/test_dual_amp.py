from types import SimpleNamespace, SimpleNamespace as NS

import torch
from torch import nn

from rsl_rl.algorithms.amp_ppo import AMPPPO
from rsl_rl.modules import ActorCritic
from rsl_rl.modules.discriminator import AMPDiscriminator
from rsl_rl.runners.amp_on_policy_runner import AmpOnPolicyRunner


def test_turn_style_router_uses_zero_linear_nonzero_angular_command():
  command = torch.tensor([
    [0.0, 0.0, 0.4],
    [0.0, 0.0, 0.0],
    [0.1, 0.0, 1.0],
    [0.0, 0.0, -3.14],
  ])
  runner = AmpOnPolicyRunner.__new__(AmpOnPolicyRunner)
  runner.device = "cpu"
  runner.cfg = {
    "amp_turn_linear_command_tolerance": 1.0e-6,
    "amp_turn_angular_command_tolerance": 1.0e-6,
  }
  runner.env = SimpleNamespace(
    unwrapped=SimpleNamespace(
      command_manager=SimpleNamespace(get_command=lambda name: command),
    ),
  )
  assert runner._turn_style_ids().tolist() == [1, 0, 0, 1]


def test_turn_stop_router_latches_until_double_support_is_still():
  command = torch.tensor([[0.0, 0.0, 1.0]])
  contact_time = torch.zeros(1, 2)
  linear_velocity = torch.zeros(1, 3)
  angular_velocity = torch.zeros(1, 3)
  scene = {
    "feet_ground_contact": NS(data=NS(current_contact_time=contact_time)),
    "robot": NS(data=NS(
      root_link_lin_vel_b=linear_velocity,
      root_link_ang_vel_b=angular_velocity,
    )),
  }
  runner = AmpOnPolicyRunner.__new__(AmpOnPolicyRunner)
  runner.device = "cpu"
  runner.cfg = {
    "amp_turn_linear_command_tolerance": 1.0e-6,
    "amp_turn_angular_command_tolerance": 1.0e-6,
    "amp_turn_stop_routing": True,
    "amp_turn_stop_contact_time_s": 0.1,
    "amp_turn_stop_linear_speed_threshold": 0.1,
    "amp_turn_stop_angular_speed_threshold": 0.2,
  }
  runner.env = NS(unwrapped=NS(
    command_manager=NS(get_command=lambda _: command), scene=scene,
  ))

  assert runner._turn_style_ids().item() == 1
  command.zero_()
  linear_velocity[0, 0] = 0.3
  contact_time.fill_(0.2)
  assert runner._turn_style_ids().item() == 1
  linear_velocity.zero_()
  contact_time[0, 1] = 0.05
  assert runner._turn_style_ids().item() == 1
  contact_time.fill_(0.2)
  assert runner._turn_style_ids().item() == 0


def test_turn_stop_router_clears_latch_on_episode_done():
  runner = AmpOnPolicyRunner.__new__(AmpOnPolicyRunner)
  runner._turn_stop_style_latch = torch.tensor([True, True])
  runner._clear_turn_style_latch(torch.tensor([0, 1]))
  assert runner._turn_stop_style_latch.tolist() == [True, False]


def test_dual_amp_updates_independent_discriminators():
  torch.manual_seed(7)
  policy = ActorCritic(45, 50, 12, actor_hidden_dims=[16], critic_hidden_dims=[16])
  discriminators = nn.ModuleDict({
    style: AMPDiscriminator(3, 2, 0.01, [16], "cpu")
    for style in ("base", "turn")
  })
  algorithm = AMPPPO(
    policy, discriminators, num_learning_epochs=2, num_mini_batches=2,
  )
  algorithm.init_storage("rl", 8, 3, [45], [50], [12])
  style_ids = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1], dtype=torch.long)
  before = {
    style: next(discriminators[style].parameters()).detach().clone()
    for style in discriminators
  }
  with torch.no_grad():
    for _ in range(3):
      algorithm.act(torch.randn(8, 45), torch.randn(8, 50))
      policy_amp = torch.randn(8, 6)
      expert_amp = torch.randn(8, 6) + 2.0
      rewards, _, _ = algorithm.predict_amp_reward(
        policy_amp, torch.rand(8), style_ids,
      )
      algorithm.process_env_step(
        rewards, torch.zeros(8), {}, policy_amp, expert_amp, style_ids,
      )
    algorithm.compute_returns(torch.randn(8, 50))
  losses = algorithm.update()
  assert losses["samples/base"] == 15
  assert losses["samples/turn"] == 9
  assert all(torch.isfinite(torch.as_tensor(value)) for value in losses.values())
  for style in discriminators:
    assert not torch.equal(before[style], next(discriminators[style].parameters()))

