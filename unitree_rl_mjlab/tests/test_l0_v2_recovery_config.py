"""Regression checks for L0_V2 recovery-oriented Stage-I settings."""

from pathlib import Path

import mjlab.tasks
import src.tasks
from mjlab.tasks.registry import load_env_cfg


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
  assert "penalty_recovery_upper_body_height_error" in cfg.rewards
  assert motion_cmd.upper_body_height_body_names == (
    "neck_roll_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
  )
  assert "upper_body_height" in [term[0] for term in terms]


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
  assert "return bad & recovery_mask" in terminations_text
