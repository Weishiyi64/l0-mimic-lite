"""Behavior checks for specialist commands, contact shaping and fresh training."""
from types import SimpleNamespace as NS
import unittest

import torch
import src.tasks
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, list_tasks
from src.tasks.amp_loco.mdp.refinement import (
  speed_scaled_feet_air_time_excess,
)


class RefinementTest(unittest.TestCase):
  def test_air_time_threshold_tightens_linearly_with_forward_speed(self):
    command = torch.tensor([
      [.8, 0., 0.],
      [1.2, 0., 0.],
      [1.6, 0., 0.],
      [-1., 0., 0.],
    ])
    current_air_time = torch.full((4, 2), .25)
    env = NS(
      scene={"feet": NS(data=NS(current_air_time=current_air_time))},
      command_manager=NS(get_command=lambda _: command),
    )
    torch.testing.assert_close(
      speed_scaled_feet_air_time_excess(env, "feet"),
      torch.tensor([.06, .10, .14, .06]),
    )

  def test_specialists_remain_disjoint_and_alternate_hard_steps(self):
    cfg = load_env_cfg('l0_flat_amp').commands['twist']
    n = 1000
    robot = NS(data=NS(root_link_lin_vel_b=torch.zeros(n, 3), root_link_ang_vel_b=torch.zeros(n, 3)))
    env = NS(num_envs=n, device='cpu', step_dt=0.02, scene={'robot': robot})
    cmd = cfg.build(env)
    cmd.reset(torch.arange(n))
    self.assertEqual(cmd.turn_env.sum().item(), 100)
    self.assertEqual(cmd.transition_env.sum().item(), 100)
    self.assertFalse((cmd.turn_env & cmd.transition_env).any())
    self.assertTrue((cmd.command[cmd.transition_env] == 0).all())
    positive = negative = False
    for _ in range(1000):
      previous = cmd.command.clone()
      cmd.compute(0.02)
      turn = cmd.command[cmd.turn_env]
      stopgo = cmd.command[cmd.transition_env]
      self.assertTrue((turn[:, :2] == 0).all())
      self.assertTrue((turn[:, 2].abs() >= 0.6).all())
      self.assertTrue((stopgo[:, 1:] == 0).all())
      v = stopgo[:, 0]
      self.assertTrue(((v == 0) | (v.abs() >= 0.6)).all())
      self.assertTrue(((v >= -1.0) & (v <= 1.6)).all())
      changed = (previous[:, 0] != cmd.command[:, 0]) & cmd.transition_env
      self.assertTrue(((previous[changed, 0] == 0) | (cmd.command[changed, 0] == 0)).all())
      positive |= bool((v > 0).any())
      negative |= bool((v < 0).any())
    self.assertTrue(positive and negative)
    subset = torch.tensor([0, 100, 150, 999])
    cmd.reset(subset)
    self.assertTrue((cmd.command[subset[cmd.transition_env[subset]]] == 0).all())

  def test_existing_task_starts_fresh_with_specialist_training(self):
    self.assertNotIn('l0_flat_amp_refine', list_tasks())
    agent = load_rl_cfg('l0_flat_amp')
    self.assertFalse(agent.resume)
    self.assertEqual(agent.max_iterations, 100000)
    cfg = load_env_cfg('l0_flat_amp')
    term = cfg.rewards['feet_air_time_excess']
    self.assertEqual(term.params['max_air_time'], .22)
    self.assertEqual(term.params['fast_max_air_time'], .18)
    self.assertEqual(term.params['speed_range'], (.8, 1.6))
    self.assertIs(term.func, speed_scaled_feet_air_time_excess)
    self.assertEqual(term.weight, -2.)
    self.assertNotIn('turn_flat_contact_penalty', cfg.rewards)
    pitch = cfg.rewards['ankle_roll_link_world_pitch']
    roll = cfg.rewards['ankle_roll_link_world_roll']
    self.assertEqual(pitch.weight, roll.weight)
    for name, value in roll.params.items():
      self.assertEqual(pitch.params[name], value)
    self.assertEqual(pitch.params['command_name'], 'twist')
    self.assertEqual(pitch.params['max_lin_speed'], .1)
    self.assertEqual(pitch.params['min_yaw_rate'], .3)
    self.assertEqual(pitch.func.__name__, 'ankle_roll_link_world_pitch')
    self.assertFalse(any('capsule_ground_contact' in s.name for s in cfg.scene.sensors))
    self.assertNotIn('stationary_reference_pose', cfg.rewards)
    self.assertEqual(cfg.rewards['stationary_joint_velocity'].weight, -.05)
    self.assertEqual(cfg.rewards['stationary_base_velocity'].params['activation_delay_s'], 1.)
    self.assertEqual(cfg.rewards['stationary_foot_fore_aft_distance'].weight, -10.)
    self.assertEqual(cfg.rewards['stationary_foot_yaw_alignment'].weight, -10.)
    self.assertEqual(cfg.commands['twist'].turn_stop_fraction, .1)
    # Retain the original curriculum envelope for ordinary environments.
    self.assertEqual(cfg.commands['twist'].ranges.lin_vel_x, (-.6, .6))
    play = load_env_cfg('l0_flat_amp', play=True)
    self.assertEqual(play.commands['twist'].turn_fraction, 0.)
    self.assertEqual(play.commands['twist'].transition_fraction, 0.)
    self.assertEqual(play.commands['twist'].turn_stop_fraction, 0.)


if __name__ == '__main__':
  torch.set_num_threads(1)
  unittest.main()
