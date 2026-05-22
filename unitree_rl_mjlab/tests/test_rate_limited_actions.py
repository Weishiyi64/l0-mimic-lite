from __future__ import annotations

import unittest

import torch


class RateLimitedJointPositionActionTest(unittest.TestCase):
  def test_rate_limit_position_targets_clips_per_joint_delta(self):
    from src.tasks.tracking.mdp.actions import rate_limit_position_targets

    desired = torch.tensor([[10.0, -10.0]], dtype=torch.float32)
    previous = torch.tensor([[0.0, 1.0]], dtype=torch.float32)
    velocity_limits = torch.tensor([[2.0, 5.0]], dtype=torch.float32)

    limited = rate_limit_position_targets(
      desired,
      previous,
      velocity_limits,
      step_dt=0.1,
    )

    torch.testing.assert_close(
      limited,
      torch.tensor([[0.2, 0.5]], dtype=torch.float32),
      rtol=0.0,
      atol=1e-6,
    )


if __name__ == "__main__":
  unittest.main()
