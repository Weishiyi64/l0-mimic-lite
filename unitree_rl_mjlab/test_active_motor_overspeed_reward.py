from __future__ import annotations

import unittest

import torch


class ActiveMotorOverspeedRewardTest(unittest.TestCase):
  def test_active_overspeed_penalizes_positive_work_only(self):
    from src.tasks.tracking.mdp.rewards import active_motor_overspeed_cost

    tau = torch.tensor(
      [
        [2.0, -2.0, -3.0, 4.0, 10.0],
        [1.0, 1.0, -1.0, -1.0, 0.0],
      ],
      dtype=torch.float32,
    )
    qd = torch.tensor(
      [
        [3.0, 3.0, -3.0, -3.0, 1.0],
        [2.0, -2.0, 2.0, -2.0, 5.0],
      ],
      dtype=torch.float32,
    )
    velocity_limit = torch.tensor([2.0, 2.0, 2.0, 2.0, 2.0], dtype=torch.float32)
    effort_limit = torch.tensor([5.0, 5.0, 5.0, 5.0, 10.0], dtype=torch.float32)

    cost = active_motor_overspeed_cost(
      tau,
      qd,
      velocity_limit=velocity_limit,
      effort_limit=effort_limit,
    )

    # Row 0: columns 0 and 2 are active overspeed. Columns 1 and 3 are passive.
    # Column 4 has positive work but is under the speed limit.
    self.assertGreater(float(cost[0]), 0.0)
    # Row 1: speed is at the limit or passive, so no active overspeed penalty.
    self.assertEqual(float(cost[1]), 0.0)

  def test_velocity_margin_can_start_penalty_before_hard_limit(self):
    from src.tasks.tracking.mdp.rewards import active_motor_overspeed_cost

    tau = torch.tensor([[2.0]], dtype=torch.float32)
    qd = torch.tensor([[1.9]], dtype=torch.float32)
    velocity_limit = torch.tensor([2.0], dtype=torch.float32)
    effort_limit = torch.tensor([5.0], dtype=torch.float32)

    no_margin_cost = active_motor_overspeed_cost(
      tau,
      qd,
      velocity_limit=velocity_limit,
      effort_limit=effort_limit,
      velocity_margin=1.0,
    )
    early_cost = active_motor_overspeed_cost(
      tau,
      qd,
      velocity_limit=velocity_limit,
      effort_limit=effort_limit,
      velocity_margin=0.9,
    )

    self.assertEqual(float(no_margin_cost[0]), 0.0)
    self.assertGreater(float(early_cost[0]), 0.0)

  def test_limit_dict_can_be_resolved_for_joint_subset(self):
    from src.tasks.tracking.mdp.rewards import _resolve_joint_limit_tensor

    resolved = _resolve_joint_limit_tensor(
      {
        ".*_hip_pitch_joint": 10.46,
        ".*_hip_roll_joint": 3.768,
        ".*_knee_joint": 10.46,
      },
      ["left_hip_roll_joint", "right_hip_roll_joint"],
      device="cpu",
      dtype=torch.float32,
    )

    torch.testing.assert_close(
      resolved,
      torch.tensor([3.768, 3.768], dtype=torch.float32),
    )


if __name__ == "__main__":
  unittest.main()
