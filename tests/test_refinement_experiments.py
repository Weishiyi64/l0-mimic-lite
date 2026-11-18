"""Check turn-stop specialists without starting a physics simulation."""
from types import SimpleNamespace as NS
import unittest

import torch
import src.tasks
from mjlab.tasks.registry import load_env_cfg


class RefinementExperimentsTest(unittest.TestCase):
  def test_turn_stop_group_alternates_and_resets_independently(self):
    cfg = load_env_cfg("l0_flat_amp")
    self.assertNotIn("stationary_reference_pose", cfg.rewards)
    self.assertEqual(cfg.rewards["stationary_joint_velocity"].weight, -.05)
    self.assertEqual(cfg.rewards["stationary_base_velocity"].params["activation_delay_s"], 1.)
    self.assertEqual(cfg.rewards["stationary_foot_yaw_alignment"].weight, -10.)
    n = 1000
    robot = NS(data=NS(root_link_lin_vel_b=torch.zeros(n, 3), root_link_ang_vel_b=torch.zeros(n, 3)))
    env = NS(num_envs=n, device="cpu", step_dt=.02, scene={"robot": robot})
    cmd = cfg.commands["twist"].build(env)
    ids = torch.arange(n)
    cmd.reset(ids)
    self.assertEqual(cmd.turn_env.sum().item(), 100)
    self.assertEqual(cmd.transition_env.sum().item(), 100)
    self.assertEqual(cmd.turn_stop_env.sum().item(), 100)
    self.assertFalse((cmd.command[cmd.turn_stop_env] != 0).any())
    seen_positive = seen_negative = seen_stop_after_turn = False
    for _ in range(600):
      previous = cmd.command.clone()
      cmd.compute(.02)
      turning = cmd.command[cmd.turn_env]
      linear_stop = cmd.command[cmd.transition_env]
      turn_stop = cmd.command[cmd.turn_stop_env]
      self.assertTrue((turning[:, 2].abs() >= .6).all())
      self.assertTrue((linear_stop[:, 1:] == 0).all())
      self.assertTrue((turn_stop[:, :2] == 0).all())
      yaw = turn_stop[:, 2]
      self.assertTrue(((yaw == 0) | ((yaw.abs() >= .6) & (yaw.abs() <= 3.14))).all())
      changed = (previous[:, 2] != cmd.command[:, 2]) & cmd.turn_stop_env
      self.assertTrue(((previous[changed, 2] == 0) | (cmd.command[changed, 2] == 0)).all())
      seen_stop_after_turn |= bool(((previous[:, 2] != 0) & (cmd.command[:, 2] == 0) & cmd.turn_stop_env).any())
      seen_positive |= bool((yaw > 0).any())
      seen_negative |= bool((yaw < 0).any())
    self.assertTrue(seen_positive and seen_negative and seen_stop_after_turn)
    subset = torch.tensor([200, 205, 299])
    cmd.reset(subset)
    self.assertTrue((cmd.command[subset] == 0).all())
    self.assertTrue((cmd.stationary_time[subset] == 0).all())


if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main()
