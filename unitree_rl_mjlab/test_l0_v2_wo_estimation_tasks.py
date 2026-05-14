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

  def test_l0_v2_motor_limits_match_urdf_joint_limits(self):
    from src.assets.robots import (
      L0_V2_ACTION_EFFORT_LIMIT,
      L0_V2_ACTION_VELOCITY_LIMIT,
    )

    expected_velocity_limits = {
      ".*_hip_pitch_joint": 10.46,
      ".*_hip_roll_joint": 3.768,
      ".*_hip_yaw_joint": 12.56,
      ".*_knee_joint": 10.46,
      ".*_ankle_pitch_joint": 27.0,
      ".*_ankle_roll_joint": 21.0,
      ".*_shoulder_pitch_joint": 10.46,
      ".*_shoulder_roll_joint": 10.46,
      ".*_elbow_roll_joint": 10.46,
      "neck_yaw_joint": 21.0,
      "neck_pitch_joint": 21.0,
      "neck_roll_joint": 21.0,
    }
    expected_effort_limits = {
      ".*_hip_pitch_joint": 36.0,
      ".*_hip_roll_joint": 27.0,
      ".*_hip_yaw_joint": 12.5,
      ".*_knee_joint": 36.0,
      ".*_ankle_pitch_joint": 14.0,
      ".*_ankle_roll_joint": 12.0,
      ".*_shoulder_pitch_joint": 5.5,
      ".*_shoulder_roll_joint": 5.5,
      ".*_elbow_roll_joint": 5.5,
      "neck_yaw_joint": 12.0,
      "neck_pitch_joint": 12.0,
      "neck_roll_joint": 12.0,
    }

    self.assertEqual(L0_V2_ACTION_VELOCITY_LIMIT, expected_velocity_limits)
    self.assertEqual(L0_V2_ACTION_EFFORT_LIMIT, expected_effort_limits)

  def test_stage_tasks_penalize_active_hip_roll_overspeed(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from src.assets.robots import (
      L0_V2_ACTION_EFFORT_LIMIT,
      L0_V2_ACTION_VELOCITY_LIMIT,
    )
    from src.tasks.tracking import mdp

    cfg = load_env_cfg("L0_V2-Stage-I-wo_estimation")
    reward = cfg.rewards["active_hip_roll_overspeed"]

    self.assertIs(reward.func, mdp.penalty_active_motor_overspeed)
    self.assertLess(reward.weight, 0.0)
    self.assertEqual(reward.params["asset_cfg"].joint_names, (".*_hip_roll_joint",))
    self.assertEqual(reward.params["velocity_limit"], L0_V2_ACTION_VELOCITY_LIMIT)
    self.assertEqual(reward.params["effort_limit"], L0_V2_ACTION_EFFORT_LIMIT)


if __name__ == "__main__":
  unittest.main()
