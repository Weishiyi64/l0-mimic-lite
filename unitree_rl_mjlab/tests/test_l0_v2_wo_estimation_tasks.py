from __future__ import annotations

import inspect
import unittest


class L0V2WoEstimationTasksTest(unittest.TestCase):
  _SIM2REAL_STAGE_TASK_IDS = (
    "L0_V2-Stage-I",
    "L0_V2-Stage-I-wo_estimation",
    "L0_V2-Stage-II",
    "L0_V2-Stage-II-wo_estimation",
    "L0_V2-Stage-II-Sequential",
    "L0_V2-Stage-II-Sequential-wo_estimation",
    "L0_V2-Stage-II-Handoff-wo_estimation",
    "L0_V2-Stage-III",
    "L0_V2-Stage-III-NoAnchorPosLinVelActor",
    "L0_V2-Stage-III-wo_estimation",
    "L0_V2-Stage-III-Stabilize-wo_estimation",
    "L0_V2-Stage-III-Distill",
  )

  def _tracking_failure_termination(self, task_id):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(task_id)
    return cfg, cfg.terminations["tracking_failure"].func

  def test_stage_training_tasks_add_explicit_tn_sim2real_randomization(self):
    import src.tasks  # noqa: F401
    from mjlab.actuator import DelayedActuatorCfg
    from mjlab.envs.mdp import dr
    from mjlab.tasks.registry import load_env_cfg
    from src.assets.robots.l0_v2.tn_actuator import L0V2TnMotorActuatorCfg

    for task_id in self._SIM2REAL_STAGE_TASK_IDS:
      with self.subTest(task_id=task_id):
        cfg = load_env_cfg(task_id)

        self.assertIn("actuator_pd_gains", cfg.events)
        self.assertIs(cfg.events["actuator_pd_gains"].func, dr.pd_gains)
        self.assertEqual(
          cfg.events["actuator_pd_gains"].params["kp_range"],
          (0.95, 1.05),
        )
        self.assertEqual(
          cfg.events["actuator_pd_gains"].params["kd_range"],
          (0.95, 1.05),
        )
        self.assertEqual(
          cfg.events["actuator_pd_gains"].params["operation"],
          "scale",
        )

        self.assertIn("actuator_delay", cfg.events)
        self.assertIs(cfg.events["actuator_delay"].func, dr.sync_actuator_delays)
        self.assertEqual(
          cfg.events["actuator_delay"].params["lag_range"],
          (0, 5),
        )

        actuators = cfg.scene.entities["robot"].articulation.actuators
        self.assertTrue(actuators)
        for actuator_cfg in actuators:
          self.assertIsInstance(actuator_cfg, DelayedActuatorCfg)
          self.assertEqual(
            actuator_cfg.delay_target,
            ("position", "velocity", "effort"),
          )
          self.assertEqual(actuator_cfg.delay_min_lag, 0)
          self.assertEqual(actuator_cfg.delay_max_lag, 5)
          self.assertIsInstance(actuator_cfg.base_cfg, L0V2TnMotorActuatorCfg)
          self.assertEqual(
            actuator_cfg.base_cfg.tn_torque_scale_range,
            (0.95, 1.05),
          )

  def test_stage_play_tasks_do_not_include_training_sim2real_randomization(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from src.assets.robots.l0_v2.tn_actuator import L0V2TnMotorActuatorCfg

    for task_id in self._SIM2REAL_STAGE_TASK_IDS:
      with self.subTest(task_id=task_id):
        cfg = load_env_cfg(task_id, play=True)

        self.assertNotIn("actuator_pd_gains", cfg.events)
        self.assertNotIn("actuator_delay", cfg.events)
        for actuator_cfg in cfg.scene.entities["robot"].articulation.actuators:
          self.assertIsInstance(actuator_cfg, L0V2TnMotorActuatorCfg)
          self.assertIsNone(actuator_cfg.tn_torque_scale_range)

  def test_stage_tasks_drop_estimation_terms_and_use_unrestricted_target_rates(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg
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

    for task_id in expected_task_ids:
      self.assertIn(task_id, registered_tasks)

      cfg = load_env_cfg(task_id)
      actor_terms = cfg.observations["actor"].terms
      self.assertNotIn("motion_anchor_pos_b", actor_terms)
      self.assertNotIn("base_lin_vel", actor_terms)

      joint_pos_action = cfg.actions["joint_pos"]
      self.assertIsInstance(joint_pos_action, RateLimitedJointPositionActionCfg)
      self.assertIsNone(joint_pos_action.velocity_limit)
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

  def test_l0_v2_motor_limits_match_tn_tables(self):
    from src.assets.robots import (
      L0_V2_ACTION_EFFORT_LIMIT,
      L0_V2_ACTION_VELOCITY_LIMIT,
    )

    expected_velocity_limits = {
      ".*_hip_pitch_joint": 53.407,
      ".*_hip_roll_joint": 10.472,
      ".*_hip_yaw_joint": 20.944,
      ".*_knee_joint": 53.407,
      ".*_ankle_pitch_joint": 32.777,
      ".*_ankle_roll_joint": 21.666,
      ".*_shoulder_pitch_joint": 50.265,
      ".*_shoulder_roll_joint": 50.265,
      ".*_elbow_roll_joint": 50.265,
      "neck_yaw_joint": 21.666,
      "neck_pitch_joint": 21.666,
      "neck_roll_joint": 21.666,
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

  def test_stage_i_matches_archived_stage1_smoothness_profile(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from src.tasks.tracking import mdp

    for task_id in ("L0_V2-Stage-I", "L0_V2-Stage-I-wo_estimation"):
      cfg = load_env_cfg(task_id)
      action_rate = cfg.rewards["action_rate_l2"]

      self.assertIs(action_rate.func, mdp.action_rate_l2_with_recovery_scale)
      self.assertEqual(action_rate.weight, -0.08)
      self.assertEqual(action_rate.params["command_name"], "motion")
      self.assertEqual(action_rate.params["recovery_scale"], 0.75)
      self.assertNotIn("soft_target_rate_overspeed", cfg.rewards)
      self.assertNotIn("soft_target_jerk_overspeed", cfg.rewards)

  def test_stage_i_penalizes_head_ground_contact_force(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from src.tasks.tracking import mdp

    for task_id in ("L0_V2-Stage-I", "L0_V2-Stage-I-wo_estimation"):
      cfg = load_env_cfg(task_id)
      sensors = {sensor.name: sensor for sensor in cfg.scene.sensors}

      self.assertIn("head_ground_contact", sensors)
      sensor = sensors["head_ground_contact"]
      self.assertEqual(sensor.primary.mode, "geom")
      self.assertEqual(sensor.primary.pattern, r"^neck_roll_link_collision_[0-4]$")
      self.assertEqual(sensor.primary.entity, "robot")
      self.assertEqual(sensor.secondary.mode, "body")
      self.assertEqual(sensor.secondary.pattern, "terrain")
      self.assertEqual(sensor.fields, ("found", "force"))
      self.assertEqual(sensor.reduce, "netforce")
      self.assertEqual(sensor.history_length, 4)

      self.assertIn("penalty_head_ground_contact_force", cfg.rewards)
      reward = cfg.rewards["penalty_head_ground_contact_force"]
      self.assertIs(reward.func, mdp.head_ground_contact_force_cost)
      self.assertLess(reward.weight, 0.0)
      self.assertEqual(reward.params["command_name"], "motion")
      self.assertEqual(reward.params["sensor_name"], "head_ground_contact")
      self.assertEqual(reward.params["force_deadband"], 5.0)
      self.assertEqual(reward.params["force_scale"], 50.0)
      self.assertEqual(reward.params["max_scaled_cost"], 10.0)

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
    self.assertIsNone(action.velocity_limit)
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

    target_rate = cfg.rewards["soft_target_rate_overspeed"]
    self.assertIs(target_rate.func, mdp.penalty_action_target_rate_overspeed)
    self.assertEqual(target_rate.params["velocity_limit"], L0_V2_ACTION_VELOCITY_LIMIT)
    self.assertEqual(target_rate.params["velocity_margin"], 1.0)
    self.assertEqual(target_rate.params["excess_cap"], 4.0)

    target_jerk = cfg.rewards["soft_target_jerk_overspeed"]
    self.assertIs(target_jerk.func, mdp.penalty_action_target_jerk_overspeed)
    self.assertEqual(target_jerk.params["velocity_limit"], L0_V2_ACTION_VELOCITY_LIMIT)
    self.assertEqual(target_jerk.params["jerk_margin"], 1.0)
    self.assertEqual(target_jerk.params["aggregation"], "topk_mean")
    self.assertEqual(target_jerk.params["top_k"], 3)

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

  def test_stage_ii_handoff_preserves_front_down_recovery_burst_capacity(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from src.tasks.tracking import mdp

    cfg = load_env_cfg("L0_V2-Stage-II-Handoff-wo_estimation")
    motion_cmd = cfg.commands["motion"]

    self.assertEqual(motion_cmd.tracking_standing_weight, (1.0, 1.0))
    self.assertEqual(motion_cmd.recovery_front_up_weight, 0.2)

    action_rate = cfg.rewards["action_rate_l2"]
    self.assertIs(action_rate.func, mdp.action_rate_l2_with_recovery_scale)
    self.assertEqual(action_rate.params["recovery_scale"], 0.5)

    target_jerk = cfg.rewards["soft_target_jerk_overspeed"]
    self.assertIs(target_jerk.func, mdp.penalty_action_target_jerk_overspeed)
    self.assertEqual(target_jerk.params["recovery_scale"], 0.35)

    post_standing_fall = cfg.rewards["penalty_recovery_post_standing_fall"]
    self.assertIs(post_standing_fall.func, mdp.penalty_recovery_post_standing_fall)
    self.assertLess(post_standing_fall.weight, 0.0)
    self.assertEqual(
      post_standing_fall.params["body_names"],
      motion_cmd.upper_body_height_body_names,
    )
    self.assertEqual(
      post_standing_fall.params["standing_height_ratio_threshold"],
      0.8,
    )
    self.assertEqual(
      post_standing_fall.params["fall_height_ratio_threshold"],
      0.65,
    )

    sensors = {sensor.name: sensor for sensor in cfg.scene.sensors}
    expected_head_contact_sensors = {
      "front": r"^neck_roll_link_collision_[01]$",
      "back": r"^neck_roll_link_collision_[23]$",
    }
    for region_name, geom_pattern in expected_head_contact_sensors.items():
      sensor_name = f"head_{region_name}_ground_contact"
      reward_name = f"penalty_head_{region_name}_ground_contact_force"

      self.assertIn(sensor_name, sensors)
      sensor = sensors[sensor_name]
      self.assertEqual(sensor.primary.mode, "geom")
      self.assertEqual(sensor.primary.pattern, geom_pattern)
      self.assertEqual(sensor.primary.entity, "robot")
      self.assertEqual(sensor.secondary.mode, "body")
      self.assertEqual(sensor.secondary.pattern, "terrain")
      self.assertEqual(sensor.fields, ("found", "force"))
      self.assertEqual(sensor.reduce, "netforce")
      self.assertEqual(sensor.history_length, 4)

      self.assertIn(reward_name, cfg.rewards)
      reward = cfg.rewards[reward_name]
      self.assertIs(reward.func, mdp.head_ground_contact_force_cost)
      self.assertLess(reward.weight, 0.0)
      self.assertEqual(reward.params["command_name"], "motion")
      self.assertEqual(reward.params["sensor_name"], sensor_name)
      self.assertEqual(reward.params["force_deadband"], 5.0)
      self.assertEqual(reward.params["force_scale"], 50.0)
      self.assertEqual(reward.params["max_scaled_cost"], 1.0)
      self.assertEqual(reward.params["cost_mode"], "bounded_exponential")
      self.assertEqual(reward.params["force_aggregation"], "max")

  def test_stage_iii_wo_estimation_extends_active_stage_ii_with_robustness(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from src.assets.robots import (
      L0_V2_ACTION_EFFORT_LIMIT,
      L0_V2_ACTION_VELOCITY_LIMIT,
    )
    from src.tasks.tracking import mdp

    stage_ii = load_env_cfg("L0_V2-Stage-II-Handoff-wo_estimation")
    cfg = load_env_cfg("L0_V2-Stage-III-wo_estimation")

    action = cfg.actions["joint_pos"]
    self.assertIsNone(action.velocity_limit)
    self.assertIsNone(action.velocity_limit_curriculum_start_multiplier)
    self.assertIsNone(action.velocity_limit_curriculum_end_multiplier)

    all_motor = cfg.rewards["soft_active_motor_overspeed"]
    self.assertIs(all_motor.func, mdp.penalty_active_motor_overspeed_with_success_curriculum)
    self.assertEqual(all_motor.params["asset_cfg"].joint_names, (".*",))
    self.assertEqual(all_motor.params["velocity_limit"], L0_V2_ACTION_VELOCITY_LIMIT)
    self.assertEqual(all_motor.params["effort_limit"], L0_V2_ACTION_EFFORT_LIMIT)
    self.assertEqual(all_motor.params["start_scale"], 0.0)
    self.assertEqual(all_motor.params["end_scale"], 1.0)
    self.assertEqual(all_motor.params["success_threshold"], 0.8)
    self.assertLess(all_motor.weight, 0.0)

    target_rate = cfg.rewards["soft_target_rate_overspeed"]
    self.assertIs(target_rate.func, mdp.penalty_action_target_rate_overspeed)
    self.assertEqual(target_rate.params["velocity_limit"], L0_V2_ACTION_VELOCITY_LIMIT)
    self.assertEqual(target_rate.params["velocity_margin"], 1.0)
    self.assertLess(target_rate.weight, 0.0)

    target_jerk = cfg.rewards["soft_target_jerk_overspeed"]
    self.assertIs(target_jerk.func, mdp.penalty_action_target_jerk_overspeed)
    self.assertEqual(target_jerk.params["velocity_limit"], L0_V2_ACTION_VELOCITY_LIMIT)
    self.assertEqual(target_jerk.params["jerk_margin"], 1.0)
    self.assertLess(target_jerk.weight, target_rate.weight)

    self.assertNotIn("reward_recovery_standing_success", cfg.rewards)
    self.assertNotIn("reward_recovery_upper_body_height_progress", cfg.rewards)
    self.assertEqual(
      cfg.commands["motion"].tracking_standing_weight,
      stage_ii.commands["motion"].tracking_standing_weight,
    )
    self.assertEqual(cfg.commands["motion"].tracking_standing_weight, (1.0, 1.0))
    self.assertIsNone(cfg.commands["motion"].tracking_standing_weight_initial)
    self.assertTrue(cfg.commands["motion"].task_conditioned_terrain_origins)
    self.assertEqual(cfg.commands["motion"].recovery_terrain_type, 0)
    self.assertFalse(cfg.commands["motion"].sequential_handoff_enabled)
    self.assertEqual(cfg.commands["motion"].pose_range, {})
    self.assertEqual(cfg.commands["motion"].velocity_range, {})
    self.assertEqual(cfg.scene.terrain.terrain_type, "generator")
    terrains = cfg.scene.terrain.terrain_generator.sub_terrains
    self.assertEqual(terrains["flat"].proportion, 0.50)
    self.assertEqual(terrains["stairs_ascending"].step_height_range, (0.0, 0.03))
    self.assertEqual(terrains["random_grid"].grid_height_range, (0.0, 0.02))
    self.assertNotIn("terrain", cfg.events)
    self.assertNotIn("push_robot", cfg.events)
    self.assertIn("motion_global_root_pos", cfg.rewards)
    self.assertIn("motion_body_pos", cfg.rewards)
    self.assertIn("motion_body_lin_vel", cfg.rewards)
    self.assertEqual(set(cfg.rewards), set(stage_ii.rewards))
    self.assertEqual(cfg.rewards["motion_body_pos"].weight, stage_ii.rewards["motion_body_pos"].weight)
    self.assertEqual(
      cfg.rewards["motion_body_pos"].params["std"],
      stage_ii.rewards["motion_body_pos"].params["std"],
    )
    self.assertNotIn("reward_recovery_reference_start_pose", cfg.rewards)

  def test_stage_iii_wo_estimation_does_not_reintroduce_heavy_recovery_spike_rewards(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("L0_V2-Stage-III-wo_estimation")

    self.assertIn("soft_active_motor_overspeed", cfg.rewards)
    self.assertNotIn("soft_right_hip_roll_max_velocity_overspeed", cfg.rewards)
    self.assertNotIn("soft_right_hip_roll_target_jerk_overspeed", cfg.rewards)
    self.assertNotIn("soft_leg_motor_overspeed", cfg.rewards)
    self.assertNotIn("soft_shoulder_motor_overspeed", cfg.rewards)
    self.assertNotIn("soft_critical_topk_joint_velocity_overspeed", cfg.rewards)
    self.assertNotIn("soft_global_topk_joint_velocity_overspeed", cfg.rewards)
    self.assertNotIn("soft_critical_joint_velocity_overspeed", cfg.rewards)
    self.assertNotIn("soft_remaining_spike_max_velocity_overspeed", cfg.rewards)
    self.assertNotIn("soft_remaining_spike_target_jerk_overspeed", cfg.rewards)
    self.assertNotIn("soft_stage_iii_finetune_leg_max_velocity_overspeed", cfg.rewards)
    self.assertNotIn("soft_stage_iii_finetune_leg_topk_velocity_overspeed", cfg.rewards)
    self.assertNotIn("soft_stage_iii_finetune_arm_max_velocity_overspeed", cfg.rewards)
    self.assertNotIn("soft_stage_iii_finetune_arm_topk_velocity_overspeed", cfg.rewards)
    self.assertNotIn("soft_stage_iii_finetune_arm_target_jerk_overspeed", cfg.rewards)

  def test_stage_iii_stabilize_wo_estimation_is_flat_smoothness_finetune(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg, list_tasks

    stage_ii = load_env_cfg("L0_V2-Stage-II-Handoff-wo_estimation")
    cfg = load_env_cfg("L0_V2-Stage-III-Stabilize-wo_estimation")
    motion_cmd = cfg.commands["motion"]

    self.assertIn("L0_V2-Stage-III-Stabilize-wo_estimation", set(list_tasks()))
    self.assertEqual(cfg.scene.terrain.terrain_type, "plane")
    self.assertNotIn("terrain", cfg.events)
    self.assertNotIn("push_robot", cfg.events)
    self.assertEqual(motion_cmd.tracking_standing_weight, (1.0, 1.0))
    self.assertIsNone(motion_cmd.tracking_standing_weight_initial)
    self.assertFalse(motion_cmd.sequential_handoff_enabled)
    self.assertFalse(motion_cmd.task_conditioned_terrain_origins)
    self.assertEqual(motion_cmd.pose_range, {})
    self.assertEqual(motion_cmd.velocity_range, {})
    self.assertEqual(
      set(stage_ii.rewards) | {
        "penalty_root_vertical_velocity",
        "penalty_root_roll_pitch_ang_vel",
      },
      set(cfg.rewards),
    )

    self.assertLess(cfg.rewards["action_rate_l2"].weight, stage_ii.rewards["action_rate_l2"].weight)
    self.assertGreater(
      cfg.rewards["action_rate_l2"].params["recovery_scale"],
      stage_ii.rewards["action_rate_l2"].params["recovery_scale"],
    )
    self.assertLess(
      cfg.rewards["soft_target_rate_overspeed"].weight,
      stage_ii.rewards["soft_target_rate_overspeed"].weight,
    )
    self.assertLess(
      cfg.rewards["soft_target_jerk_overspeed"].weight,
      stage_ii.rewards["soft_target_jerk_overspeed"].weight,
    )
    self.assertEqual(cfg.rewards["soft_target_rate_overspeed"].params["velocity_margin"], 0.8)
    self.assertEqual(cfg.rewards["soft_target_jerk_overspeed"].params["jerk_margin"], 0.6)
    self.assertEqual(cfg.rewards["soft_target_jerk_overspeed"].params["top_k"], 5)
    self.assertGreater(cfg.rewards["soft_target_jerk_overspeed"].params["warmup_steps"], 0)
    self.assertLess(
      cfg.rewards["soft_active_motor_overspeed"].weight,
      stage_ii.rewards["soft_active_motor_overspeed"].weight,
    )
    self.assertNotIn("soft_stage_iii_finetune_leg_max_velocity_overspeed", cfg.rewards)
    self.assertNotIn("soft_global_topk_joint_velocity_overspeed", cfg.rewards)

  def test_stage_i_recovery_allows_slower_smoother_getup(self):
    cfg, termination = self._tracking_failure_termination(
      "L0_V2-Stage-I-wo_estimation"
    )

    self.assertEqual(cfg.episode_length_s, 10.0)
    self.assertEqual(termination.bad_tracking_time_threshold_s, 4.0)

    action_rate = cfg.rewards["action_rate_l2"]
    from src.tasks.tracking import mdp
    self.assertIs(action_rate.func, mdp.action_rate_l2_with_recovery_scale)
    self.assertAlmostEqual(action_rate.weight, -0.08)
    self.assertEqual(action_rate.params["command_name"], "motion")
    self.assertAlmostEqual(action_rate.params["recovery_scale"], 0.75)
    self.assertNotIn("soft_target_rate_overspeed", cfg.rewards)
    self.assertNotIn("soft_target_jerk_overspeed", cfg.rewards)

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

  def test_l0_v2_stage_reward_params_match_reward_signatures(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    for task_id in (
      "L0_V2-Stage-I-wo_estimation",
      "L0_V2-Stage-II-wo_estimation",
      "L0_V2-Stage-III-wo_estimation",
    ):
      cfg = load_env_cfg(task_id)
      for reward_name, reward in cfg.rewards.items():
        signature = inspect.signature(reward.func)
        if any(
          param.kind is inspect.Parameter.VAR_KEYWORD
          for param in signature.parameters.values()
        ):
          continue
        unexpected_params = set(reward.params) - set(signature.parameters)
        self.assertEqual(
          unexpected_params,
          set(),
          f"{task_id}.{reward_name} has params not accepted by "
          f"{reward.func.__module__}.{reward.func.__name__}",
        )


if __name__ == "__main__":
  unittest.main()
