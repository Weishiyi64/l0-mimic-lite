from __future__ import annotations

import unittest


class L0V2PureMimicTaskTest(unittest.TestCase):
  def test_pure_mimic_task_is_registered_and_uses_full_tracking_observations(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg
    from mjlab.tasks.tracking.mdp import MotionCommandCfg
    from src.tasks.tracking.mdp import MotionStandingCommandCfg

    self.assertIn("L0_V2-Pure-Mimic", set(list_tasks()))

    cfg = load_env_cfg("L0_V2-Pure-Mimic")
    motion_cmd = cfg.commands["motion"]
    actor_terms = cfg.observations["actor"].terms
    critic_terms = cfg.observations["critic"].terms

    self.assertIsInstance(motion_cmd, MotionCommandCfg)
    self.assertNotIsInstance(motion_cmd, MotionStandingCommandCfg)
    self.assertIn("motion_anchor_pos_b", actor_terms)
    self.assertIn("base_lin_vel", actor_terms)
    self.assertIn("motion_anchor_pos_b", critic_terms)
    self.assertIn("base_lin_vel", critic_terms)
    self.assertNotIn("push_robot", cfg.events)
    self.assertNotIn("reward_recovery_upper_body_height_progress", cfg.rewards)
    self.assertNotIn("reward_recovery_standing_success", cfg.rewards)
    self.assertFalse(hasattr(motion_cmd, "tracking_standing_weight"))
    self.assertFalse(hasattr(motion_cmd, "sequential_handoff_enabled"))

  def test_pure_mimic_uses_strict_tracking_rewards(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("L0_V2-Pure-Mimic")

    expected = {
      "motion_global_root_pos": (0.8, 0.20),
      "motion_global_root_ori": (0.8, 0.30),
      "motion_body_pos": (1.5, 0.20),
      "motion_body_ori": (1.5, 0.30),
      "motion_body_lin_vel": (1.5, 0.70),
      "motion_body_ang_vel": (1.5, 2.00),
    }
    for reward_name, (weight, std) in expected.items():
      reward = cfg.rewards[reward_name]
      self.assertAlmostEqual(reward.weight, weight)
      self.assertAlmostEqual(reward.params["std"], std)

  def test_pure_mimic_keeps_tn_action_path_without_target_rate_hard_limit(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from src.tasks.tracking.mdp.actions import RateLimitedJointPositionActionCfg

    cfg = load_env_cfg("L0_V2-Pure-Mimic")
    joint_pos_action = cfg.actions["joint_pos"]

    self.assertIsInstance(joint_pos_action, RateLimitedJointPositionActionCfg)
    self.assertIsNone(joint_pos_action.velocity_limit)
    self.assertIsNone(joint_pos_action.velocity_limit_curriculum_start_multiplier)
    self.assertIsNone(joint_pos_action.velocity_limit_curriculum_end_multiplier)

  def test_pure_mimic_play_config_starts_reference_without_training_noise(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("L0_V2-Pure-Mimic", play=True)
    motion_cmd = cfg.commands["motion"]

    self.assertEqual(motion_cmd.pose_range, {})
    self.assertEqual(motion_cmd.velocity_range, {})
    self.assertEqual(motion_cmd.sampling_mode, "start")
    self.assertFalse(cfg.observations["actor"].enable_corruption)
    self.assertNotIn("push_robot", cfg.events)


if __name__ == "__main__":
  unittest.main()
