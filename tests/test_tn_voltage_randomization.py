"""Regressions for battery-voltage randomization of the motor TN curves."""

import unittest
from types import SimpleNamespace

import torch

import src.tasks  # Register tasks before loading their configurations.
from mjlab.tasks.registry import load_env_cfg
from src.assets.robots.luvbotic_l0.tn_actuator import (
    TnMotorTable,
    clip_effort_by_tn_table,
)
from src.tasks.amp_loco.mdp.events import randomize_tn_supply_voltage


class _FakeTnActuator:
    def __init__(self, num_envs: int, num_joints: int):
        self.scale = torch.ones(num_envs, num_joints)

    def set_tn_speed_scale(self, env_ids, speed_scale):
        self.scale[env_ids] = speed_scale[:, None]


class TnVoltageRandomizationTest(unittest.TestCase):
    def test_speed_axis_is_scaled_without_scaling_torque(self):
        table = TnMotorTable(speed=(0.0, 10.0, 20.0), torque=(10.0, 10.0, 0.0), max_speed=20.0)
        effort = torch.full((3,), 100.0)
        velocity = torch.tensor([5.0, 10.0, 15.0])
        torque_limit = torch.full((3,), 100.0)

        nominal = clip_effort_by_tn_table(effort, velocity, table, torque_limit)
        half_speed = clip_effort_by_tn_table(
            effort, velocity, table, torque_limit, tn_speed_scale=0.5,
        )

        torch.testing.assert_close(nominal, torch.tensor([10.0, 10.0, 5.0]))
        torch.testing.assert_close(half_speed, torch.tensor([10.0, 0.0, 0.0]))

    def test_one_sample_is_shared_by_all_motors_in_each_environment(self):
        first = _FakeTnActuator(8, 2)
        second = _FakeTnActuator(8, 3)
        env = SimpleNamespace(
            num_envs=8,
            device="cpu",
            scene={"robot": SimpleNamespace(actuators=[first, SimpleNamespace(base_actuator=second)])},
        )
        randomize_tn_supply_voltage(env, None, (33.0, 42.0), 48.0)

        self.assertTrue(torch.all(first.scale >= 33.0 / 48.0))
        self.assertTrue(torch.all(first.scale <= 42.0 / 48.0))
        torch.testing.assert_close(first.scale, first.scale[:, :1].expand_as(first.scale))
        torch.testing.assert_close(second.scale, first.scale[:, :1].expand_as(second.scale))

    def test_training_config_enables_per_episode_voltage_randomization(self):
        event = load_env_cfg("l0_flat_amp").events["tn_supply_voltage"]
        self.assertEqual(event.mode, "reset")
        self.assertEqual(event.params["voltage_range"], (33.0, 42.0))
        self.assertEqual(event.params["nominal_voltage"], 48.0)


if __name__ == "__main__":
    unittest.main()
