from __future__ import annotations

import unittest


class L0V2WoEstimationTasksTest(unittest.TestCase):
  def test_stage_tasks_drop_estimation_terms_and_use_velocity_limits(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg
    from src.assets.robots import L0_V2_ACTION_VELOCITY_LIMIT
    from src.tasks.tracking.mdp.actions import RateLimitedJointPositionActionCfg

    expected_task_ids = (
      "L0_V2-Stage-I-wo_estimation",
      "L0_V2-Stage-II-wo_estimation",
      "L0_V2-Stage-III-wo_estimation",
    )

    registered_tasks = set(list_tasks())
    for task_id in expected_task_ids:
      self.assertIn(task_id, registered_tasks)

      cfg = load_env_cfg(task_id)
      actor_terms = cfg.observations["actor"].terms
      self.assertNotIn("motion_anchor_pos_b", actor_terms)
      self.assertNotIn("base_lin_vel", actor_terms)

      joint_pos_action = cfg.actions["joint_pos"]
      self.assertIsInstance(joint_pos_action, RateLimitedJointPositionActionCfg)
      self.assertEqual(joint_pos_action.velocity_limit, L0_V2_ACTION_VELOCITY_LIMIT)


if __name__ == "__main__":
  unittest.main()
