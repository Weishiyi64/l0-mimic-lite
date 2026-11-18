"""Check zero targets, contact/command gates and invariances of the three trials."""
from dataclasses import asdict
from types import SimpleNamespace as NS
import math
import unittest

import torch
import src.tasks
from mjlab.tasks.registry import load_env_cfg
from src.tasks.amp_loco.mdp.stationary_pose_ablation import (
  configure_stationary_pose_experiment,
  stationary_hip_yaw_zero_l2,
  stationary_body_lateral_center_l2,
)


class StationaryPoseAblationTest(unittest.TestCase):
  def test_hip_yaw_zero_is_physical_immediate_symmetric_and_command_gated(self):
    joints = torch.zeros(5, 12)
    joints[:, 2] = .5
    joints[:, 8] = .25
    joints[1, [2, 8]] = torch.tensor([-.25, -.5])
    command = torch.zeros(5, 3)
    command[2, 0] = .2
    command[3, 1] = -.2
    command[4, 2] = 1.
    env = NS(scene={"robot": NS(data=NS(joint_pos=joints))},
             command_manager=NS(get_command=lambda _: command))
    cost = stationary_hip_yaw_zero_l2(env, NS(name="robot", joint_ids=[2, 8]))
    torch.testing.assert_close(cost, torch.tensor([.3125, .3125, 0., 0., 0.]))

  def test_body_center_uses_relative_lateral_error_only_on_settled_double_support(self):
    n = 7
    feet = torch.tensor([[[0., .1, 0.], [0., -.1, 0.]]]).repeat(n, 1, 1)
    root = torch.tensor([[.3, .02, .45]]).repeat(n, 1)
    quat = torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1)
    contact_time = torch.full((n, 2), .2)
    contact_time[1, 0] = 0.
    contact_time[2] = .099
    contact_time[3] = .1
    command = torch.zeros(n, 3)
    command[4, 0] = .2
    command[5, 1] = .2
    command[6, 2] = -.2
    robot = NS(data=NS(body_link_pos_w=feet, root_link_pos_w=root, root_link_quat_w=quat))
    env = NS(scene={"robot": robot, "feet": NS(data=NS(current_contact_time=contact_time))},
             command_manager=NS(get_command=lambda _: command))
    cost = stationary_body_lateral_center_l2(env, NS(name="robot", body_ids=[0, 1]), sensor_name="feet")
    torch.testing.assert_close(cost, torch.tensor([.0004, 0., 0., .0004, 0., 0., 0.]))

  def test_body_center_preserves_translation_yaw_rotation_and_reflection(self):
    feet = torch.tensor([[[0., .1, 0.], [0., -.1, 0.]]]).repeat(4, 1, 1)
    root = torch.tensor([[.3, .02, .45]]).repeat(4, 1)
    quat = torch.tensor([[1., 0., 0., 0.]]).repeat(4, 1)
    shift = torch.tensor([10., -7., .2])
    feet[1] += shift
    root[1] += shift
    rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    feet[2] = feet[2] @ rotation.T
    root[2] = root[2] @ rotation.T
    quat[2] = torch.tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
    feet[3] = feet[3, [1, 0]] * torch.tensor([1., -1., 1.])
    root[3] *= torch.tensor([1., -1., 1.])
    robot = NS(data=NS(body_link_pos_w=feet, root_link_pos_w=root, root_link_quat_w=quat))
    env = NS(scene={"robot": robot, "feet": NS(data=NS(current_contact_time=torch.ones(4, 2)))},
             command_manager=NS(get_command=lambda _: torch.zeros(4, 3)))
    cost = stationary_body_lateral_center_l2(env, NS(name="robot", body_ids=[0, 1]), sensor_name="feet")
    torch.testing.assert_close(cost, torch.full((4,), .0004), atol=1.e-8, rtol=1.e-4)

  def test_three_trials_preserve_the_same_turn_stop_baseline(self):
    baseline = load_env_cfg("l0_flat_amp")
    extras = {
      "hip-yaw-zero": {"stationary_hip_yaw_zero"},
      "body-center": {"stationary_body_lateral_center"},
      "both": {"stationary_hip_yaw_zero", "stationary_body_lateral_center"},
    }
    for variant, names in extras.items():
      cfg = load_env_cfg("l0_flat_amp")
      configure_stationary_pose_experiment(cfg, variant)
      self.assertEqual(set(cfg.rewards) - set(baseline.rewards), names)
      for name, reward in baseline.rewards.items():
        self.assertEqual(asdict(cfg.rewards[name]), asdict(reward))
      self.assertEqual(asdict(cfg.commands["twist"]), asdict(baseline.commands["twist"]))


if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main()
