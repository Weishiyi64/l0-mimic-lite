from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import torch


class L0V2SequentialHandoffTest(unittest.TestCase):
  def test_handoff_requires_consecutive_standing_steps(self):
    from src.tasks.tracking.mdp.commands import update_sequential_handoff_state

    counts = torch.tensor([0, 1, 24, 24], dtype=torch.long)
    height_ratio = torch.tensor([0.9, 0.7, 0.81, 0.95], dtype=torch.float32)
    recovery_mask = torch.tensor([True, True, True, False])

    next_counts, handoff = update_sequential_handoff_state(
      height_ratio=height_ratio,
      recovery_mask=recovery_mask,
      stable_counts=counts,
      threshold=0.8,
      stable_steps=25,
    )

    torch.testing.assert_close(
      next_counts,
      torch.tensor([1, 0, 25, 0], dtype=torch.long),
      rtol=0,
      atol=0,
    )
    torch.testing.assert_close(
      handoff,
      torch.tensor([False, False, True, False]),
      rtol=0,
      atol=0,
    )

  def test_stage_ii_sequential_tasks_use_g1_style_mixed_resets(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg

    registered_tasks = set(list_tasks())

    for task_id in (
      "L0_V2-Stage-II-Sequential",
      "L0_V2-Stage-II-Sequential-wo_estimation",
    ):
      self.assertIn(task_id, registered_tasks)
      cfg = load_env_cfg(task_id)
      motion_cmd = cfg.commands["motion"]
      action = cfg.actions["joint_pos"]

      self.assertIsNone(action.velocity_limit)
      self.assertEqual(motion_cmd.tracking_standing_weight, (0.5, 0.5))
      self.assertIsNone(motion_cmd.tracking_standing_weight_initial)
      self.assertFalse(motion_cmd.sequential_handoff_enabled)

    wo_cfg = load_env_cfg("L0_V2-Stage-II-Sequential-wo_estimation")
    self.assertNotIn("motion_anchor_pos_b", wo_cfg.observations["actor"].terms)
    self.assertNotIn("base_lin_vel", wo_cfg.observations["actor"].terms)

  def test_stage_ii_handoff_task_matches_old_stage_ii_except_wo_estimation_and_tn_motors(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg
    from src.assets.robots import L0_V2_ACTION_EFFORT_LIMIT, L0_V2_ACTION_VELOCITY_LIMIT

    self.assertIn("L0_V2-Stage-II-Handoff-wo_estimation", set(list_tasks()))

    cfg = load_env_cfg("L0_V2-Stage-II-Handoff-wo_estimation")
    motion_cmd = cfg.commands["motion"]
    actor_terms = cfg.observations["actor"].terms
    action = cfg.actions["joint_pos"]

    self.assertEqual(motion_cmd.tracking_standing_weight, (1.0, 1.0))
    self.assertIsNone(motion_cmd.tracking_standing_weight_initial)
    self.assertFalse(motion_cmd.sequential_handoff_enabled)
    self.assertFalse(hasattr(motion_cmd, "sequential_handoff_min_recovery_time_s"))
    self.assertFalse(hasattr(motion_cmd, "sequential_handoff_max_root_lin_vel"))
    self.assertFalse(hasattr(motion_cmd, "sequential_handoff_max_root_ang_vel"))
    self.assertNotIn("motion_anchor_pos_b", actor_terms)
    self.assertNotIn("base_lin_vel", actor_terms)
    self.assertIsNone(action.velocity_limit)

    self.assertIn("soft_active_motor_overspeed", cfg.rewards)
    motor_reward = cfg.rewards["soft_active_motor_overspeed"]
    self.assertEqual(motor_reward.params["velocity_limit"], L0_V2_ACTION_VELOCITY_LIMIT)
    self.assertEqual(motor_reward.params["effort_limit"], L0_V2_ACTION_EFFORT_LIMIT)
    self.assertIn("soft_target_rate_overspeed", cfg.rewards)
    self.assertIn("soft_target_jerk_overspeed", cfg.rewards)

    for reward_name in (
      "reward_recovery_upper_body_height_progress",
      "reward_recovery_standing_success",
      "penalty_recovery_settle_action_rate",
      "penalty_recovery_settle_joint_vel",
      "penalty_recovery_settle_root_lin_vel",
      "penalty_recovery_settle_root_ang_vel",
    ):
      self.assertNotIn(reward_name, cfg.rewards)


class L0V2MotionFeasibilityTest(unittest.TestCase):
  def _load_script(self):
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_l0_v2_motion_feasibility.py"
    spec = importlib.util.spec_from_file_location("check_l0_v2_motion_feasibility", script)
    self.assertIsNotNone(spec)
    assert spec is not None
    self.assertIsNotNone(spec.loader)
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

  def test_joint_speed_ratios_expose_untrackable_reference_segments(self):
    module = self._load_script()
    joint_pos = module.np.array(
      [
        [0.0, 0.0],
        [1.0, 1.0],
        [1.5, 5.0],
      ],
      dtype=module.np.float64,
    )
    velocity_limit = module.np.array([1.0, 4.0], dtype=module.np.float64)

    ratios = module.compute_joint_speed_ratios(
      joint_pos,
      velocity_limit,
      dt=0.5,
    )
    summary = module.summarize_joint_speed_ratios(
      ratios,
      joint_names=["slow_joint", "fast_joint"],
    )

    self.assertEqual(ratios.shape, (2, 2))
    self.assertAlmostEqual(summary["max_ratio"], 2.0)
    self.assertAlmostEqual(summary["over_limit_pct"], 75.0)
    self.assertEqual(summary["worst_joint"], "slow_joint")
    self.assertAlmostEqual(summary["by_joint"][0]["max_ratio"], 2.0)
    self.assertAlmostEqual(summary["by_joint"][1]["over_limit_pct"], 50.0)


if __name__ == "__main__":
  unittest.main()
