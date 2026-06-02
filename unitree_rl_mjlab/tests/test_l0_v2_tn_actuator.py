from __future__ import annotations

import unittest

import torch


class L0V2TnActuatorTest(unittest.TestCase):
  def test_piecewise_interpolation_preserves_exact_multi_point_curve(self):
    from src.assets.robots.l0_v2.tn_actuator import (
      TnMotorTable,
      interpolate_tn_torque,
    )

    table = TnMotorTable(
      speed=(0.00, 0.31, 10.79, 15.50, 19.58, 21.666),
      torque=(12.0, 12.0, 9.0, 6.0, 3.0, 0.0),
      max_speed=21.666,
    )
    speed = torch.tensor(
      [[0.0, 0.31, 5.55, 10.79, 13.145, 15.50, 17.54, 19.58, 21.666, 30.0]],
      dtype=torch.float32,
    )

    torque = interpolate_tn_torque(speed, table)

    expected = torch.tensor(
      [[12.0, 12.0, 10.5, 9.0, 7.5, 6.0, 4.5, 3.0, 0.0, 0.0]],
      dtype=torch.float32,
    )
    torch.testing.assert_close(torque, expected, rtol=1.0e-5, atol=1.0e-5)

  def test_symmetric_tn_clip_uses_absolute_speed_for_both_torque_signs(self):
    from src.assets.robots.l0_v2.tn_actuator import (
      TnMotorTable,
      clip_effort_by_tn_table,
    )

    table = TnMotorTable(
      speed=(0.0, 10.0, 20.0),
      torque=(8.0, 4.0, 0.0),
      max_speed=20.0,
    )
    effort = torch.tensor([[10.0, -10.0, 3.0, -3.0]], dtype=torch.float32)
    joint_vel = torch.tensor([[10.0, -10.0, 30.0, -30.0]], dtype=torch.float32)
    joint_limit = torch.full_like(effort, 8.0)

    clipped = clip_effort_by_tn_table(effort, joint_vel, table, joint_limit)

    expected = torch.tensor([[4.0, -4.0, 0.0, -0.0]], dtype=torch.float32)
    torch.testing.assert_close(clipped, expected, rtol=0.0, atol=1.0e-6)

  def test_tn_clip_can_scale_motor_strength_before_force_limit_clip(self):
    from src.assets.robots.l0_v2.tn_actuator import (
      TnMotorTable,
      clip_effort_by_tn_table,
    )

    table = TnMotorTable(
      speed=(0.0, 10.0, 20.0),
      torque=(8.0, 4.0, 0.0),
      max_speed=20.0,
    )
    effort = torch.tensor([[10.0, -10.0, 10.0]], dtype=torch.float32)
    joint_vel = torch.tensor([[0.0, 10.0, 20.0]], dtype=torch.float32)
    joint_limit = torch.full_like(effort, 100.0)
    motor_strength = torch.tensor([[0.5, 0.75, 0.5]], dtype=torch.float32)

    clipped = clip_effort_by_tn_table(
      effort,
      joint_vel,
      table,
      joint_limit,
      tn_torque_scale=motor_strength,
    )

    expected = torch.tensor([[4.0, -3.0, 0.0]], dtype=torch.float32)
    torch.testing.assert_close(clipped, expected, rtol=0.0, atol=1.0e-6)

  def test_l0_v2_joint_motor_mapping_uses_requested_motor_types(self):
    from src.assets.robots.l0_v2.l0_v2_constants import (
      L0_V2_JOINT_MOTOR_TYPES,
      L0_V2_MOTOR_TN_TABLES,
      l0_v2_motor_type_for_joint,
    )

    self.assertEqual(l0_v2_motor_type_for_joint("left_hip_roll_joint"), "DM4340P")
    self.assertEqual(l0_v2_motor_type_for_joint("right_knee_joint"), "RS06")
    self.assertEqual(l0_v2_motor_type_for_joint("neck_pitch_joint"), "EC2806")
    self.assertEqual(L0_V2_JOINT_MOTOR_TYPES["ankle_roll"], "EC2806")
    self.assertEqual(
      L0_V2_MOTOR_TN_TABLES["EC2806"].torque,
      (12.0, 12.0, 9.0, 6.0, 3.0, 0.0),
    )

  def test_default_l0_v2_articulation_uses_explicit_tn_motor_actuators(self):
    from src.assets.robots.l0_v2.l0_v2_constants import L0_V2_ARTICULATION
    from src.assets.robots.l0_v2.tn_actuator import L0V2TnMotorActuatorCfg

    self.assertTrue(L0_V2_ARTICULATION.actuators)
    for actuator_cfg in L0_V2_ARTICULATION.actuators:
      self.assertIsInstance(actuator_cfg, L0V2TnMotorActuatorCfg)
      self.assertGreater(actuator_cfg.stiffness, 0.0)
      self.assertGreater(actuator_cfg.damping, 0.0)
      self.assertGreater(actuator_cfg.effort_limit, 0.0)
      self.assertIn(
        actuator_cfg.motor_type,
        {
          "DM4340P",
          "DM4310P",
          "RS00",
          "EC2806",
          "RS06",
          "RS05",
        },
      )

  def test_sim2real_l0_v2_articulation_wraps_tn_motors_with_command_delay(self):
    from mjlab.actuator import DelayedActuatorCfg
    from src.assets.robots.l0_v2.l0_v2_constants import (
      L0_V2_SIM2REAL_ARTICULATION,
    )
    from src.assets.robots.l0_v2.tn_actuator import L0V2TnMotorActuatorCfg

    self.assertTrue(L0_V2_SIM2REAL_ARTICULATION.actuators)
    for actuator_cfg in L0_V2_SIM2REAL_ARTICULATION.actuators:
      self.assertIsInstance(actuator_cfg, DelayedActuatorCfg)
      self.assertEqual(
        actuator_cfg.delay_target,
        ("position", "velocity", "effort"),
      )
      self.assertEqual(actuator_cfg.delay_min_lag, 0)
      self.assertEqual(actuator_cfg.delay_max_lag, 5)
      self.assertIsInstance(actuator_cfg.base_cfg, L0V2TnMotorActuatorCfg)
      self.assertEqual(actuator_cfg.base_cfg.tn_torque_scale_range, (0.95, 1.05))


if __name__ == "__main__":
  unittest.main()
