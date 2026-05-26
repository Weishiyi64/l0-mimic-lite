from __future__ import annotations

import unittest


class L0V2WoEstimationTasksTest(unittest.TestCase):
  def _tracking_failure_termination(self, task_id):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(task_id)
    return cfg, cfg.terminations["tracking_failure"].func

  def test_stage_tasks_drop_estimation_terms_and_use_unrestricted_target_rates(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg
    from src.assets.robots import L0_V2_ACTION_VELOCITY_LIMIT
    from src.tasks.tracking.mdp.actions import RateLimitedJointPositionActionCfg

    expected_task_ids = (
      "L0_V2-Stage-I-wo_estimation",
      "L0_V2-Stage-II-wo_estimation",
      "L0_V2-Stage-III-wo_estimation",
    )
    removed_task_ids = (
      "L0_V2-Stage-IV-wo_estimation",
      "L0_V2-Stage-V-wo_estimation",
      "L0_V2-Stage-VI-wo_estimation",
      "L0_V2-Stage-VII-wo_estimation",
    )

    registered_tasks = set(list_tasks())
    stage_i_velocity_limit = {
      joint_pattern: limit * 2.0
      for joint_pattern, limit in L0_V2_ACTION_VELOCITY_LIMIT.items()
    }
    expected_velocity_limits = {
      "L0_V2-Stage-I-wo_estimation": stage_i_velocity_limit,
      "L0_V2-Stage-II-wo_estimation": L0_V2_ACTION_VELOCITY_LIMIT,
      "L0_V2-Stage-III-wo_estimation": L0_V2_ACTION_VELOCITY_LIMIT,
    }

    for task_id in expected_task_ids:
      self.assertIn(task_id, registered_tasks)

      cfg = load_env_cfg(task_id)
      actor_terms = cfg.observations["actor"].terms
      self.assertNotIn("motion_anchor_pos_b", actor_terms)
      self.assertNotIn("base_lin_vel", actor_terms)

      joint_pos_action = cfg.actions["joint_pos"]
      self.assertIsInstance(joint_pos_action, RateLimitedJointPositionActionCfg)
      self.assertEqual(joint_pos_action.velocity_limit, expected_velocity_limits[task_id])
      self.assertIsNone(joint_pos_action.velocity_limit_curriculum_start_multiplier)
      self.assertIsNone(joint_pos_action.velocity_limit_curriculum_end_multiplier)
    for task_id in removed_task_ids:
      self.assertNotIn(task_id, registered_tasks)

  def test_generic_l0_v2_tasks_keep_unrestricted_target_rates(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from src.tasks.tracking.mdp.actions import RateLimitedJointPositionActionCfg

    for task_id in (
      "L0_V2-Tracking",
      "L0_V2-Tracking-No-State-Estimation",
      "L0_V2-Tracking-Standing",
      "L0_V2-Checkpoint",
    ):
      cfg = load_env_cfg(task_id)
      joint_pos_action = cfg.actions["joint_pos"]
      self.assertIsInstance(joint_pos_action, RateLimitedJointPositionActionCfg)
      self.assertIsNone(joint_pos_action.velocity_limit)

  def test_l0_v2_motor_limits_match_recovery_finetune_limits(self):
    from src.assets.robots import (
      L0_V2_ACTION_EFFORT_LIMIT,
      L0_V2_ACTION_VELOCITY_LIMIT,
    )

    expected_velocity_limits = {
      ".*_hip_pitch_joint": 16.0,
      ".*_hip_roll_joint": 8.0,
      ".*_hip_yaw_joint": 16.0,
      ".*_knee_joint": 23.0,
      ".*_ankle_pitch_joint": 33.0,
      ".*_ankle_roll_joint": 14.0,
      ".*_shoulder_pitch_joint": 26.0,
      ".*_shoulder_roll_joint": 17.0,
      ".*_elbow_roll_joint": 22.0,
      "neck_yaw_joint": 13.0,
      "neck_pitch_joint": 10.0,
      "neck_roll_joint": 10.0,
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

  def test_stage_tasks_do_not_penalize_hip_roll_speed_during_getup_training(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("L0_V2-Stage-I-wo_estimation")
    self.assertNotIn("active_hip_roll_overspeed", cfg.rewards)
    self.assertNotIn("soft_active_motor_overspeed", cfg.rewards)

  def test_stage_ii_uses_simple_getup_support_and_soft_speed_curriculum(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from src.assets.robots import (
      L0_V2_ACTION_EFFORT_LIMIT,
      L0_V2_ACTION_VELOCITY_LIMIT,
    )
    from src.tasks.tracking import mdp

    cfg = load_env_cfg("L0_V2-Stage-II-wo_estimation")

    action = cfg.actions["joint_pos"]
    self.assertEqual(action.velocity_limit, L0_V2_ACTION_VELOCITY_LIMIT)
    self.assertIsNone(action.velocity_limit_curriculum_start_multiplier)
    self.assertIsNone(action.velocity_limit_curriculum_end_multiplier)

    self.assertIn("soft_active_motor_overspeed", cfg.rewards)
    reward = cfg.rewards["soft_active_motor_overspeed"]
    self.assertIs(reward.func, mdp.penalty_active_motor_overspeed_with_success_curriculum)
    self.assertLess(reward.weight, 0.0)
    self.assertEqual(reward.params["asset_cfg"].joint_names, (".*",))
    self.assertEqual(reward.params["velocity_limit"], L0_V2_ACTION_VELOCITY_LIMIT)
    self.assertEqual(reward.params["effort_limit"], L0_V2_ACTION_EFFORT_LIMIT)
    self.assertEqual(reward.params["velocity_margin"], 1.0)
    self.assertEqual(reward.params["start_scale"], 0.0)
    self.assertEqual(reward.params["end_scale"], 1.0)
    self.assertEqual(reward.params["success_threshold"], 0.8)

    motion_cmd = cfg.commands["motion"]
    self.assertEqual(
      motion_cmd.upper_body_height_body_names,
      ("neck_roll_link", "left_shoulder_roll_link", "right_shoulder_roll_link"),
    )
    self.assertEqual(motion_cmd.tracking_standing_weight, (0.2, 0.8))

    self.assertEqual(
      set(cfg.rewards).intersection({
        "reward_recovery_roll_to_front_up",
        "reward_recovery_roll_gravity_alignment",
        "reward_recovery_roll_success",
        "reward_recovery_roll_front_z_progress",
        "penalty_recovery_roll_base_gravity_error",
        "penalty_recovery_roll_torso_gravity_error",
        "penalty_recovery_roll_knee_gravity_error",
        "penalty_recovery_roll_stall",
      }),
      set(),
    )
    self.assertIn("reward_recovery_standing_success", cfg.rewards)
    self.assertIn("reward_recovery_upper_body_height_progress", cfg.rewards)
    self.assertEqual(
      cfg.rewards["reward_recovery_standing_success"].params["body_names"],
      motion_cmd.upper_body_height_body_names,
    )

  def test_no_speedlimit_tasks_use_implicit_motor_without_speed_limits(self):
    import src.tasks  # noqa: F401
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.tasks.registry import list_tasks, load_env_cfg
    from src.assets.robots.l0_v2.l0_v2_constants import L0_V2_ARTICULATION
    from src.tasks.tracking.mdp.actions import RateLimitedJointPositionActionCfg

    registered_tasks = set(list_tasks())
    expected_task_ids = (
      "L0_V2-Stage-I-NoSpeedLimit",
      "L0_V2-Stage-I-NoSpeedLimit-wo_estimation",
      "L0_V2-Stage-II-NoSpeedLimit",
      "L0_V2-Stage-II-NoSpeedLimit-wo_estimation",
    )
    for task_id in expected_task_ids:
      self.assertIn(task_id, registered_tasks)
      cfg = load_env_cfg(task_id)
      action = cfg.actions["joint_pos"]
      self.assertIsInstance(action, RateLimitedJointPositionActionCfg)
      self.assertIsNone(action.velocity_limit)
      self.assertIsNone(action.velocity_limit_curriculum_start_multiplier)
      self.assertIsNone(action.velocity_limit_curriculum_end_multiplier)

    stage_ii = load_env_cfg("L0_V2-Stage-II-NoSpeedLimit-wo_estimation")
    self.assertNotIn("soft_active_motor_overspeed", stage_ii.rewards)
    self.assertNotIn("motion_anchor_pos_b", stage_ii.observations["actor"].terms)
    self.assertNotIn("base_lin_vel", stage_ii.observations["actor"].terms)
    self.assertTrue(
      all(
        isinstance(actuator, BuiltinPositionActuatorCfg)
        for actuator in L0_V2_ARTICULATION.actuators
      )
    )

  def test_stage_iii_adds_soft_speed_refinement_without_hard_limits(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from src.assets.robots import (
      L0_V2_ACTION_EFFORT_LIMIT,
      L0_V2_ACTION_VELOCITY_LIMIT,
    )
    from src.tasks.tracking import mdp

    cfg = load_env_cfg("L0_V2-Stage-III-wo_estimation")

    action = cfg.actions["joint_pos"]
    self.assertEqual(action.velocity_limit, L0_V2_ACTION_VELOCITY_LIMIT)
    self.assertIsNone(action.velocity_limit_curriculum_start_multiplier)
    self.assertIsNone(action.velocity_limit_curriculum_end_multiplier)

    all_motor = cfg.rewards["soft_active_motor_overspeed"]
    self.assertIs(all_motor.func, mdp.penalty_active_motor_overspeed_with_success_curriculum)
    self.assertEqual(all_motor.params["asset_cfg"].joint_names, (".*",))
    self.assertEqual(all_motor.params["velocity_limit"], L0_V2_ACTION_VELOCITY_LIMIT)
    self.assertEqual(all_motor.params["effort_limit"], L0_V2_ACTION_EFFORT_LIMIT)
    self.assertTrue(all_motor.params["recovery_only"])
    self.assertEqual(all_motor.params["start_scale"], 0.85)
    self.assertEqual(all_motor.params["end_scale"], 1.0)
    self.assertEqual(all_motor.params["success_threshold"], 0.85)
    self.assertEqual(all_motor.params["ema_alpha"], 0.002)
    self.assertEqual(all_motor.params["warmup_steps"], 0)
    self.assertEqual(
      all_motor.params["curriculum_start_step_name"],
      "_stage_iii_finetune_speed_curriculum_start_step",
    )
    self.assertLess(all_motor.weight, 0.0)

    leg_motor = cfg.rewards["soft_leg_motor_overspeed"]
    self.assertIs(leg_motor.func, mdp.penalty_active_motor_overspeed_with_success_curriculum)
    self.assertEqual(
      leg_motor.params["asset_cfg"].joint_names,
      (
        "right_knee_joint",
        "left_knee_joint",
        "left_hip_roll_joint",
        "right_hip_roll_joint",
        "left_hip_pitch_joint",
      ),
    )
    self.assertTrue(leg_motor.params["recovery_only"])
    self.assertLess(leg_motor.weight, all_motor.weight)

    shoulder_motor = cfg.rewards["soft_shoulder_motor_overspeed"]
    self.assertIs(shoulder_motor.func, mdp.penalty_active_motor_overspeed_with_success_curriculum)
    self.assertEqual(
      shoulder_motor.params["asset_cfg"].joint_names,
      (
        "right_shoulder_pitch_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "right_shoulder_roll_joint",
      ),
    )
    self.assertTrue(shoulder_motor.params["recovery_only"])
    self.assertLess(shoulder_motor.weight, 0.0)
    self.assertGreater(shoulder_motor.weight, leg_motor.weight)

    target_rewards = {
      "soft_target_rate_overspeed": ((".*",), -0.02),
      "soft_leg_target_rate_overspeed": (
        (
          "right_knee_joint",
          "left_knee_joint",
          "left_hip_roll_joint",
          "right_hip_roll_joint",
          "left_hip_pitch_joint",
        ),
        -0.04,
      ),
      "soft_shoulder_target_rate_overspeed": (
        (
          "right_shoulder_pitch_joint",
          "left_shoulder_pitch_joint",
          "left_shoulder_roll_joint",
          "right_shoulder_roll_joint",
        ),
        -0.02,
      ),
    }
    for reward_name, (joint_names, weight) in target_rewards.items():
      target_rate = cfg.rewards[reward_name]
      self.assertIs(target_rate.func, mdp.penalty_action_target_rate_overspeed)
      self.assertEqual(target_rate.params["action_name"], "joint_pos")
      self.assertEqual(target_rate.params["joint_names"], joint_names)
      self.assertEqual(target_rate.params["velocity_limit"], L0_V2_ACTION_VELOCITY_LIMIT)
      self.assertEqual(target_rate.params["velocity_margin"], 1.0)
      self.assertEqual(target_rate.params["excess_cap"], 3.0)
      self.assertTrue(target_rate.params["recovery_only"])
      self.assertEqual(target_rate.params["start_scale"], 0.85)
      self.assertEqual(target_rate.params["end_scale"], 1.0)
      self.assertEqual(target_rate.params["success_threshold"], 0.85)
      self.assertEqual(target_rate.params["ema_alpha"], 0.002)
      self.assertEqual(target_rate.params["warmup_steps"], 0)
      self.assertEqual(
        target_rate.params["curriculum_start_step_name"],
        "_stage_iii_finetune_speed_curriculum_start_step",
      )
      self.assertAlmostEqual(target_rate.weight, weight)

    self.assertIn("reward_recovery_standing_success", cfg.rewards)
    self.assertIn("reward_recovery_upper_body_height_progress", cfg.rewards)

    critical_velocity = cfg.rewards["soft_critical_joint_velocity_overspeed"]
    self.assertIs(critical_velocity.func, mdp.penalty_joint_velocity_overspeed_with_success_curriculum)
    self.assertEqual(
      critical_velocity.params["asset_cfg"].joint_names,
      (
        "right_knee_joint",
        "right_hip_roll_joint",
        "left_hip_roll_joint",
        "left_hip_pitch_joint",
        "right_hip_pitch_joint",
        "left_knee_joint",
      ),
    )
    self.assertTrue(critical_velocity.params["recovery_only"])
    self.assertEqual(critical_velocity.params["velocity_margin"], 1.0)
    self.assertLess(critical_velocity.weight, leg_motor.weight)

    critical_target_rate = cfg.rewards["soft_critical_target_rate_overspeed"]
    self.assertIs(critical_target_rate.func, mdp.penalty_action_target_rate_overspeed)
    self.assertEqual(
      critical_target_rate.params["joint_names"],
      critical_velocity.params["asset_cfg"].joint_names,
    )
    self.assertEqual(critical_target_rate.params["excess_cap"], 2.0)
    self.assertLess(critical_target_rate.weight, -0.04)

    self.assertIn("motion_global_root_pos", cfg.rewards)
    self.assertIn("motion_body_pos", cfg.rewards)
    self.assertIn("motion_body_lin_vel", cfg.rewards)
    self.assertNotIn("reward_recovery_reference_start_pose", cfg.rewards)

  def test_stage_iii_finetune_folds_in_recovery_spike_suppression(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from src.tasks.tracking import mdp

    cfg = load_env_cfg("L0_V2-Stage-III-wo_estimation")

    for reward_name in (
      "soft_active_motor_overspeed",
      "soft_leg_motor_overspeed",
      "soft_shoulder_motor_overspeed",
      "soft_target_rate_overspeed",
      "soft_leg_target_rate_overspeed",
      "soft_shoulder_target_rate_overspeed",
    ):
      reward = cfg.rewards[reward_name]
      self.assertEqual(reward.params["start_scale"], 0.85)
      self.assertEqual(reward.params["warmup_steps"], 0)
      self.assertEqual(
        reward.params["curriculum_start_step_name"],
        "_stage_iii_finetune_speed_curriculum_start_step",
      )

    self.assertNotIn("soft_right_hip_roll_max_velocity_overspeed", cfg.rewards)
    self.assertNotIn("soft_right_hip_roll_target_jerk_overspeed", cfg.rewards)

    core_topk = cfg.rewards["soft_critical_topk_joint_velocity_overspeed"]
    self.assertIs(core_topk.func, mdp.penalty_joint_velocity_overspeed_with_success_curriculum)
    self.assertEqual(core_topk.params["aggregation"], "topk_mean")
    self.assertEqual(core_topk.params["top_k"], 2)
    self.assertEqual(core_topk.params["velocity_margin"], 0.95)

    global_topk = cfg.rewards["soft_global_topk_joint_velocity_overspeed"]
    self.assertIs(global_topk.func, mdp.penalty_joint_velocity_overspeed_with_success_curriculum)
    self.assertEqual(global_topk.params["aggregation"], "topk_mean")
    self.assertEqual(global_topk.params["top_k"], 3)
    self.assertEqual(global_topk.params["velocity_margin"], 0.9)

    global_jerk = cfg.rewards["soft_remaining_spike_target_jerk_overspeed"]
    self.assertIs(global_jerk.func, mdp.penalty_action_target_jerk_overspeed)
    self.assertEqual(global_jerk.params["joint_names"], global_topk.params["asset_cfg"].joint_names)
    self.assertEqual(global_jerk.params["aggregation"], "topk_mean")
    self.assertEqual(global_jerk.params["top_k"], 3)
    self.assertEqual(global_jerk.params["jerk_margin"], 0.75)
    self.assertTrue(global_jerk.params["recovery_only"])

    leg_joints = (
      "left_hip_roll_joint",
      "right_hip_roll_joint",
      "left_hip_pitch_joint",
      "right_hip_pitch_joint",
      "right_knee_joint",
      "left_knee_joint",
    )
    arm_joints = (
      "left_shoulder_pitch_joint",
      "right_shoulder_pitch_joint",
      "left_shoulder_roll_joint",
      "right_shoulder_roll_joint",
      "left_elbow_roll_joint",
      "right_elbow_roll_joint",
    )

    leg_max = cfg.rewards["soft_stage_iii_finetune_leg_max_velocity_overspeed"]
    self.assertIs(leg_max.func, mdp.penalty_joint_velocity_overspeed_with_success_curriculum)
    self.assertEqual(leg_max.params["asset_cfg"].joint_names, leg_joints)
    self.assertEqual(leg_max.params["aggregation"], "max")
    self.assertEqual(leg_max.params["velocity_margin"], 0.85)
    self.assertLessEqual(leg_max.weight, -4.0)

    arm_max = cfg.rewards["soft_stage_iii_finetune_arm_max_velocity_overspeed"]
    self.assertIs(arm_max.func, mdp.penalty_joint_velocity_overspeed_with_success_curriculum)
    self.assertEqual(arm_max.params["asset_cfg"].joint_names, arm_joints)
    self.assertEqual(arm_max.params["aggregation"], "max")
    self.assertEqual(arm_max.params["velocity_margin"], 0.55)
    self.assertLess(arm_max.weight, leg_max.weight)

    leg_topk = cfg.rewards["soft_stage_iii_finetune_leg_topk_velocity_overspeed"]
    self.assertEqual(leg_topk.params["aggregation"], "topk_mean")
    self.assertEqual(leg_topk.params["top_k"], 3)
    self.assertEqual(leg_topk.params["velocity_margin"], 0.9)

    arm_topk = cfg.rewards["soft_stage_iii_finetune_arm_topk_velocity_overspeed"]
    self.assertEqual(arm_topk.params["aggregation"], "topk_mean")
    self.assertEqual(arm_topk.params["top_k"], 3)
    self.assertEqual(arm_topk.params["velocity_margin"], 0.6)

    arm_jerk = cfg.rewards["soft_stage_iii_finetune_arm_target_jerk_overspeed"]
    self.assertIs(arm_jerk.func, mdp.penalty_action_target_jerk_overspeed)
    self.assertEqual(arm_jerk.params["joint_names"], arm_joints)
    self.assertEqual(arm_jerk.params["jerk_margin"], 0.55)
    self.assertEqual(arm_jerk.params["aggregation"], "topk_mean")
    self.assertTrue(arm_jerk.params["recovery_only"])

  def test_stage_i_recovery_allows_slower_smoother_getup(self):
    cfg, termination = self._tracking_failure_termination(
      "L0_V2-Stage-I-wo_estimation"
    )

    self.assertEqual(cfg.episode_length_s, 10.0)
    self.assertEqual(termination.bad_tracking_time_threshold_s, 4.0)

    action_rate = cfg.rewards["action_rate_l2"]
    self.assertAlmostEqual(action_rate.weight, -8.0e-2)
    self.assertAlmostEqual(action_rate.params["recovery_scale"], 0.75)

    power = cfg.rewards["electrical_power_cost"]
    self.assertAlmostEqual(power.weight, -4.0)
    self.assertAlmostEqual(power.params["recovery_scale"], 0.25)

  def test_later_recovery_stages_keep_longer_tolerance(self):
    for task_id in (
      "L0_V2-Stage-II-wo_estimation",
      "L0_V2-Stage-III-wo_estimation",
    ):
      _cfg, termination = self._tracking_failure_termination(task_id)
      self.assertEqual(termination.bad_tracking_time_threshold_s, 4.0)

  def test_l0_v2_training_uses_local_tensorboard_logger(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_rl_cfg

    for task_id in (
      "L0_V2-Stage-I-wo_estimation",
      "L0_V2-Stage-II-wo_estimation",
      "L0_V2-Stage-III-wo_estimation",
    ):
      cfg = load_rl_cfg(task_id)
      self.assertEqual(cfg.logger, "tensorboard")


if __name__ == "__main__":
  unittest.main()
