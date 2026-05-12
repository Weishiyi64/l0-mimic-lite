"""Regression checks for L0_V2 recovery-oriented Stage-I settings."""

import importlib.util
from pathlib import Path

import torch

import mjlab.tasks
import src.tasks
from mjlab.tasks.registry import load_env_cfg
from src.tasks.tracking.mdp.commands import (
  RECOVERY_PHASE_GETUP,
  RECOVERY_PHASE_ROLL,
  _recovery_phase_from_front_z,
  _sample_stratified_recovery_init_ids,
  _split_recovery_init_pose_ids,
)


def test_stage_i_biases_sampling_toward_recovery() -> None:
  cfg = load_env_cfg("L0_V2-Stage-I")
  motion_cmd = cfg.commands["motion"]

  assert motion_cmd.tracking_standing_weight == (0.2, 0.8)
  assert motion_cmd.tracking_standing_weight_initial == (0.5, 0.5)
  assert motion_cmd.tracking_curriculum_body_pos_threshold == 0.25
  assert motion_cmd.tracking_curriculum_anchor_pos_threshold == 0.4


def test_stage_i_has_upper_body_recovery_rewards_and_termination() -> None:
  cfg = load_env_cfg("L0_V2-Stage-I")
  motion_cmd = cfg.commands["motion"]
  terms = cfg.terminations["tracking_failure"].func.terms

  assert "reward_recovery_upper_body_height" in cfg.rewards
  assert "reward_recovery_roll_to_front_up" in cfg.rewards
  assert "reward_recovery_roll_success" in cfg.rewards
  assert "reward_recovery_roll_front_z_progress" in cfg.rewards
  assert "penalty_recovery_roll_stall" in cfg.rewards
  assert "penalty_recovery_upper_body_height_error" in cfg.rewards
  assert motion_cmd.recovery_front_up_weight == 0.5
  assert motion_cmd.recovery_front_up_threshold == 0.5
  assert motion_cmd.recovery_roll_success_threshold == 0.5
  assert motion_cmd.upper_body_height_body_names == (
    "neck_roll_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
  )
  assert "upper_body_height" in [term[0] for term in terms]


def test_stage_i_roll_reward_prefers_threshold_success_over_progress() -> None:
  cfg = load_env_cfg("L0_V2-Stage-I")
  motion_cmd = cfg.commands["motion"]
  base_gravity_penalty = cfg.rewards["penalty_recovery_roll_base_gravity_error"]
  torso_gravity_penalty = cfg.rewards["penalty_recovery_roll_torso_gravity_error"]
  knee_gravity_penalty = cfg.rewards["penalty_recovery_roll_knee_gravity_error"]
  success_reward = cfg.rewards["reward_recovery_roll_success"]
  progress_reward = cfg.rewards["reward_recovery_roll_front_z_progress"]
  action_rate_penalty = cfg.rewards["action_rate_l2"]

  assert motion_cmd.recovery_roll_body_names == (
    "base_link",
    "neck_roll_link",
    "left_knee_link",
    "right_knee_link",
  )
  assert "reward_recovery_roll_gravity_alignment" not in cfg.rewards
  assert base_gravity_penalty.weight == -2.0
  assert base_gravity_penalty.params["body_names"] == ("base_link",)
  assert torso_gravity_penalty.weight == -2.0
  assert torso_gravity_penalty.params["body_names"] == ("neck_roll_link",)
  assert knee_gravity_penalty.weight == -2.0
  assert knee_gravity_penalty.params["body_names"] == (
    "left_knee_link",
    "right_knee_link",
  )
  assert success_reward.weight >= 20.0
  assert success_reward.params["front_up_threshold"] == 0.5
  assert progress_reward.weight <= 2.0
  assert progress_reward.params["margin"] >= 0.01
  assert action_rate_penalty.params["recovery_scale"] >= 0.4


def test_recovery_metrics_are_logged_separately() -> None:
  commands_text = Path("src/tasks/tracking/mdp/commands.py").read_text()
  terminations_text = Path("src/tasks/tracking/mdp/terminations.py").read_text()

  assert 'self.metrics[f"recovery/{metric_name}"]' in commands_text
  assert 'self.metrics[f"tracking/{metric_name}"]' in commands_text
  assert 'self.metrics["recovery/fraction"]' in commands_text
  assert 'self.metrics["recovery/error_upper_body_height"]' in commands_text
  assert 'self.metrics["tracking/error_upper_body_height"]' in commands_text
  assert 'self.metrics["curriculum/tracking_weight"]' in commands_text
  assert 'self.metrics["curriculum/recovery_weight"]' in commands_text
  assert 'self.metrics["recovery/roll_alignment"]' in commands_text
  assert 'self.metrics["recovery/roll_min_alignment"]' in commands_text
  assert 'self.metrics["recovery/roll_success_event"]' in commands_text
  assert "return bad & recovery_mask" in terminations_text


def test_recovery_init_selection_uses_quaternion_slice() -> None:
  commands_text = Path("src/tasks/tracking/mdp/commands.py").read_text()

  assert "init_root_states[:, 3:7]" in commands_text
  assert (
    'select_most_diverse_quaternions(self.init_robot_data["robot_root_states_xyzw"]'
    not in commands_text
  )


def test_recovery_init_sampling_can_balance_front_up_and_front_down() -> None:
  root_states = torch.zeros(4, 13)
  # wxyz quaternions:
  # +90 deg about local Y maps local +X to world -Z: front-down.
  # -90 deg about local Y maps local +X to world +Z: front-up.
  root_states[:, 3:7] = torch.tensor([
    [0.7071068, 0.0, -0.7071068, 0.0],
    [0.7071068, 0.0, -0.7071068, 0.0],
    [0.7071068, 0.0, 0.7071068, 0.0],
    [0.7071068, 0.0, 0.7071068, 0.0],
  ])
  selected_ids = torch.arange(4)

  front_up_ids, front_down_ids = _split_recovery_init_pose_ids(
    root_states,
    selected_ids,
    front_up_threshold=0.5,
  )
  sampled_ids = _sample_stratified_recovery_init_ids(
    front_up_ids,
    front_down_ids,
    num_samples=100,
    front_up_weight=0.5,
    device="cpu",
  )

  assert set(front_up_ids.tolist()) == {0, 1}
  assert set(front_down_ids.tolist()) == {2, 3}
  assert torch.isin(sampled_ids[:50], front_up_ids).all()
  assert torch.isin(sampled_ids[50:], front_down_ids).all()


def test_recovery_eval_reports_front_orientation_buckets() -> None:
  verify_text = Path("scripts/verify_l0_v2_recovery_play.sh").read_text()

  assert "front_up_root_gt_0p25_success_pct" in verify_text
  assert "front_down_root_gt_0p25_success_pct" in verify_text
  assert "front_up_upper_gt_80pct_target_success_pct" in verify_text
  assert "front_down_upper_gt_80pct_target_success_pct" in verify_text
  assert "front_up_root_near_target_5cm_success_pct" in verify_text
  assert "front_down_root_near_target_5cm_success_pct" in verify_text
  assert "front_up_upper_err_lt_5cm_success_pct" in verify_text
  assert "front_down_upper_err_lt_5cm_success_pct" in verify_text


def test_recovery_phase_starts_getup_for_front_up_and_roll_for_front_down() -> None:
  front_z = torch.tensor([0.9, 0.51, 0.0, -0.51, -0.9])

  phases = _recovery_phase_from_front_z(front_z, front_up_threshold=0.5)

  assert phases.tolist() == [
    RECOVERY_PHASE_GETUP,
    RECOVERY_PHASE_GETUP,
    RECOVERY_PHASE_ROLL,
    RECOVERY_PHASE_ROLL,
    RECOVERY_PHASE_ROLL,
  ]


def test_recovery_eval_reports_front_down_roll_success() -> None:
  verify_text = Path("scripts/verify_l0_v2_recovery_play.sh").read_text()

  assert "front_down_roll_success_pct" in verify_text
  assert "front_up_kept_front_up_pct" in verify_text
  assert "front_down_roll_alignment_success_pct" in verify_text
  assert "front_down_roll_success_event_pct" in verify_text
  assert "front_down_roll_phase_to_getup_pct" in verify_text


def _load_recovery_eval_metrics():
  module_path = Path("scripts/recovery_eval_metrics.py")
  assert module_path.exists()
  spec = importlib.util.spec_from_file_location(
    "recovery_eval_metrics", module_path
  )
  assert spec is not None
  assert spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def test_recovery_eval_verdict_uses_target_relative_standing_success() -> None:
  metrics = _load_recovery_eval_metrics()

  summary = {
    "root_near_target_5cm_success_pct": 75.0,
    "upper_err_lt_5cm_success_pct": 75.0,
    "body_err_lt_5cm_success_pct": 25.0,
    "upper_gt_80pct_target_success_pct": 0.0,
    "root_gt_0p25_success_pct": 0.0,
  }

  assert metrics.select_recovery_verdict(summary) == "PASS_STANDING"


def test_recovery_eval_verdict_uses_body_tracking_before_partial_getup() -> None:
  metrics = _load_recovery_eval_metrics()

  summary = {
    "root_near_target_5cm_success_pct": 25.0,
    "upper_err_lt_5cm_success_pct": 25.0,
    "body_err_lt_5cm_success_pct": 75.0,
    "upper_gt_80pct_target_success_pct": 0.0,
    "root_gt_0p25_success_pct": 100.0,
  }

  assert metrics.select_recovery_verdict(summary) == "PASS_TRACKING_RECOVERY"


def test_recovery_eval_verdict_keeps_partial_getup_for_root_only_success() -> None:
  metrics = _load_recovery_eval_metrics()

  summary = {
    "root_near_target_5cm_success_pct": 75.0,
    "upper_err_lt_5cm_success_pct": 25.0,
    "body_err_lt_5cm_success_pct": 25.0,
    "upper_gt_80pct_target_success_pct": 0.0,
    "root_gt_0p25_success_pct": 100.0,
  }

  assert metrics.select_recovery_verdict(summary) == "PARTIAL_GETUP"
