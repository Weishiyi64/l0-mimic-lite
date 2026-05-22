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

  def test_target_rate_overspeed_cost_uses_processed_position_targets(self):
    from src.tasks.tracking.mdp.rewards import action_target_rate_overspeed_cost

    current = torch.tensor(
      [
        [0.25, 1.00],
        [0.02, 0.40],
      ],
      dtype=torch.float32,
    )
    previous = torch.zeros_like(current)
    velocity_limit = torch.tensor([10.0, 20.0], dtype=torch.float32)

    cost = action_target_rate_overspeed_cost(
      current,
      previous,
      velocity_limit=velocity_limit,
      step_dt=0.02,
      velocity_margin=1.0,
      excess_cap=3.0,
    )

    self.assertGreater(float(cost[0]), 0.0)
    self.assertEqual(float(cost[1]), 0.0)

  def test_target_rate_overspeed_cost_can_select_joint_subset(self):
    from src.tasks.tracking.mdp.rewards import action_target_rate_overspeed_cost

    current = torch.tensor([[0.25, 1.00, 0.02]], dtype=torch.float32)
    previous = torch.zeros_like(current)
    velocity_limit = torch.tensor([10.0, 20.0, 1.0], dtype=torch.float32)

    all_cost = action_target_rate_overspeed_cost(
      current,
      previous,
      velocity_limit=velocity_limit,
      step_dt=0.02,
      velocity_margin=1.0,
      joint_ids=torch.tensor([0, 1, 2]),
    )
    subset_cost = action_target_rate_overspeed_cost(
      current,
      previous,
      velocity_limit=velocity_limit,
      step_dt=0.02,
      velocity_margin=1.0,
      joint_ids=torch.tensor([2]),
    )

    self.assertGreater(float(all_cost[0]), float(subset_cost[0]))
    self.assertEqual(float(subset_cost[0]), 0.0)

  def test_joint_velocity_overspeed_cost_penalizes_passive_spikes(self):
    from src.tasks.tracking.mdp.rewards import joint_velocity_overspeed_cost

    joint_vel = torch.tensor(
      [
        [8.0, -18.0, 4.0],
        [2.0, -5.0, 7.0],
      ],
      dtype=torch.float32,
    )
    velocity_limit = torch.tensor([10.0, 10.0, 5.0], dtype=torch.float32)

    cost = joint_velocity_overspeed_cost(
      joint_vel,
      velocity_limit=velocity_limit,
      velocity_margin=1.0,
    )

    self.assertGreater(float(cost[0]), 0.0)
    self.assertGreater(float(cost[1]), 0.0)
    self.assertGreater(float(cost[0]), float(cost[1]))

  def test_joint_velocity_overspeed_cost_can_focus_worst_spike(self):
    from src.tasks.tracking.mdp.rewards import joint_velocity_overspeed_cost

    joint_vel = torch.tensor([[20.0, 11.0, 10.5]], dtype=torch.float32)
    velocity_limit = torch.tensor([10.0, 10.0, 10.0], dtype=torch.float32)

    mean_cost = joint_velocity_overspeed_cost(
      joint_vel,
      velocity_limit=velocity_limit,
      aggregation="mean",
    )
    max_cost = joint_velocity_overspeed_cost(
      joint_vel,
      velocity_limit=velocity_limit,
      aggregation="max",
    )
    top2_cost = joint_velocity_overspeed_cost(
      joint_vel,
      velocity_limit=velocity_limit,
      aggregation="topk_mean",
      top_k=2,
    )

    self.assertGreater(float(max_cost[0]), float(top2_cost[0]))
    self.assertGreater(float(top2_cost[0]), float(mean_cost[0]))

  def test_target_jerk_overspeed_cost_penalizes_direction_reversal(self):
    from src.tasks.tracking.mdp.rewards import target_jerk_overspeed_cost

    previous_previous = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
    previous = torch.tensor([[0.2, 0.1]], dtype=torch.float32)
    current = torch.tensor([[-0.2, 0.2]], dtype=torch.float32)
    velocity_limit = torch.tensor([10.0, 10.0], dtype=torch.float32)

    cost = target_jerk_overspeed_cost(
      current,
      previous,
      previous_previous,
      velocity_limit=velocity_limit,
      step_dt=0.02,
      jerk_margin=1.0,
    )

    self.assertGreater(float(cost[0]), 0.0)

  def test_success_curriculum_scale_uses_stage_local_warmup_cap(self):
    from src.tasks.tracking.mdp.rewards import _success_curriculum_scale

    class Env:
      common_step_counter = 1000
      extras = {"log": {}}

    env = Env()
    ema = torch.tensor(1.0, dtype=torch.float32)

    initial_scale = _success_curriculum_scale(
      env,
      ema=ema,
      start_scale=0.05,
      end_scale=1.0,
      warmup_steps=10000,
      curriculum_start_step_name="_test_curriculum_start_step",
      log_prefix="test_speed",
    )
    env.common_step_counter = 6000
    mid_scale = _success_curriculum_scale(
      env,
      ema=ema,
      start_scale=0.05,
      end_scale=1.0,
      warmup_steps=10000,
      curriculum_start_step_name="_test_curriculum_start_step",
      log_prefix="test_speed",
    )
    env.common_step_counter = 11000
    final_scale = _success_curriculum_scale(
      env,
      ema=ema,
      start_scale=0.05,
      end_scale=1.0,
      warmup_steps=10000,
      curriculum_start_step_name="_test_curriculum_start_step",
      log_prefix="test_speed",
    )

    self.assertAlmostEqual(float(initial_scale), 0.05, places=5)
    self.assertAlmostEqual(float(mid_scale), 0.525, places=5)
    self.assertAlmostEqual(float(final_scale), 1.0, places=5)
    self.assertEqual(env.extras["log"]["Metrics/test_speed_warmup_elapsed_steps"], 10000)


if __name__ == "__main__":
  unittest.main()
