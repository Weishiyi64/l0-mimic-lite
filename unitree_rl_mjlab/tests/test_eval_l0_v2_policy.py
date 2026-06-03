from __future__ import annotations

import importlib.util
import argparse
from pathlib import Path
import unittest

import torch


def load_eval_module():
  script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_l0_v2_policy.py"
  spec = importlib.util.spec_from_file_location("eval_l0_v2_policy", script_path)
  if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load {script_path}")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


class EvalL0V2PolicyTest(unittest.TestCase):
  def test_classifies_active_and_passive_overspeed(self):
    module = load_eval_module()
    force = torch.tensor([[[2.0, -2.0, -3.0, 4.0]]], dtype=torch.float64)
    joint_vel = torch.tensor([[[3.0, 3.0, -3.0, -3.0]]], dtype=torch.float64)
    vel_limit = torch.tensor([2.0, 2.0, 2.0, 2.0], dtype=torch.float64)
    force_limit = torch.tensor([5.0, 5.0, 5.0, 5.0], dtype=torch.float64)
    summary, by_joint = module.summarize_motor_limits(
      force=force,
      joint_vel=joint_vel,
      target_pos=None,
      step_dt=0.02,
      force_limit=force_limit,
      velocity_limit=vel_limit,
      joint_names=["active_pos", "passive_pos", "active_neg", "passive_neg"],
    )

    self.assertEqual(summary["overspeed_samples"], 4)
    self.assertEqual(summary["active_overspeed_samples"], 2)
    self.assertEqual(summary["passive_overspeed_samples"], 2)
    rows = {row["joint_name"]: row for row in by_joint}
    self.assertEqual(rows["active_pos"]["active_overspeed_samples"], 1)
    self.assertEqual(rows["active_neg"]["active_overspeed_samples"], 1)
    self.assertEqual(rows["passive_pos"]["passive_overspeed_samples"], 1)
    self.assertEqual(rows["passive_neg"]["passive_overspeed_samples"], 1)

  def test_reports_target_rate_limit_ratio(self):
    module = load_eval_module()
    target_pos = torch.tensor(
      [
        [[0.0, 0.0]],
        [[0.02, 0.04]],
        [[0.04, 0.12]],
      ],
      dtype=torch.float64,
    )
    force = torch.zeros_like(target_pos)
    joint_vel = torch.zeros_like(target_pos)
    vel_limit = torch.tensor([1.0, 2.0], dtype=torch.float64)
    force_limit = torch.tensor([5.0, 5.0], dtype=torch.float64)
    summary, by_joint = module.summarize_motor_limits(
      force=force,
      joint_vel=joint_vel,
      target_pos=target_pos,
      step_dt=0.02,
      force_limit=force_limit,
      velocity_limit=vel_limit,
      joint_names=["limited", "over"],
    )

    self.assertAlmostEqual(summary["target_rate_max_limit_ratio"], 2.0)
    self.assertAlmostEqual(by_joint[0]["target_rate_max_limit_ratio"], 1.0)
    self.assertAlmostEqual(by_joint[1]["target_rate_max_limit_ratio"], 2.0)
    self.assertGreater(by_joint[1]["target_rate_over_limit_pct"], 0.0)

  def test_motor_heatmap_extrema_keep_corresponding_signed_values(self):
    module = load_eval_module()
    force = torch.tensor(
      [
        [[-1.0], [3.0]],
        [[-4.0], [2.0]],
      ],
      dtype=torch.float64,
    )
    joint_vel = torch.tensor(
      [
        [[10.0], [20.0]],
        [[30.0], [-50.0]],
      ],
      dtype=torch.float64,
    )

    extrema = module.motor_heatmap_extrema(force, joint_vel, joint_id=0)

    self.assertEqual(extrema["max_abs_torque_nm"], -4.0)
    self.assertEqual(extrema["velocity_at_max_abs_torque_rad_s"], 30.0)
    self.assertEqual(extrema["max_abs_velocity_rad_s"], -50.0)
    self.assertEqual(extrema["torque_at_max_abs_velocity_nm"], 2.0)

  def test_sequential_handoff_waits_for_stable_standing(self):
    module = load_eval_module()
    stable_counts = torch.tensor([0, 1, 2, 5], dtype=torch.long)
    already_tracking = torch.tensor([False, False, False, True])
    height_ratio = torch.tensor([0.7, 0.9, 0.95, 1.0], dtype=torch.float32)

    next_counts, handoff = module.update_sequential_handoff_state(
      height_ratio=height_ratio,
      already_tracking=already_tracking,
      stable_counts=stable_counts,
      threshold=0.8,
      stable_steps=3,
    )

    torch.testing.assert_close(next_counts, torch.tensor([0, 2, 3, 6]))
    torch.testing.assert_close(
      handoff,
      torch.tensor([False, False, True, False]),
    )

  def test_configure_env_can_keep_training_randomizations_for_robust_eval(self):
    module = load_eval_module()
    args = argparse.Namespace(
      task_id="L0_V2-Stage-II-Handoff-wo_estimation",
      motion_file="src/assets/motions/l0_v2/dance1_subject2_pure_mimic_policy_30k_recorded.npz",
      num_envs=4,
      mode="sequential",
      eval_env_mode="robust",
      keep_terminations=True,
      keep_push=True,
    )

    env_cfg, _agent_cfg = module.configure_env(args)

    self.assertIn("actuator_pd_gains", env_cfg.events)
    self.assertIn("actuator_delay", env_cfg.events)
    self.assertIn("push_robot", env_cfg.events)
    self.assertNotEqual(env_cfg.terminations, {})

    clean_args = argparse.Namespace(**{**vars(args), "eval_env_mode": "clean"})
    clean_env_cfg, _agent_cfg = module.configure_env(clean_args)

    self.assertNotIn("actuator_pd_gains", clean_env_cfg.events)
    self.assertNotIn("actuator_delay", clean_env_cfg.events)


if __name__ == "__main__":
  unittest.main()
