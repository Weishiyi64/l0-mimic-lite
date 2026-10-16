from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import yaml

MIMIC_LITE_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_SCRIPTS = MIMIC_LITE_ROOT / "scripts" / "deploy"
if str(DEPLOY_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(DEPLOY_SCRIPTS))

from monolithic_policy_config import (
    load_policy_action_scale,
    load_policy_deploy_config,
)


class MonolithicPolicyConfigTests(unittest.TestCase):
    def write_config(self, config: dict) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "policy.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return path

    def test_action_scale_is_reordered_to_controller_joint_order(self):
        path = self.write_config(
            {
                "policy_joint_names": ["neck_yaw_joint", "left_shoulder_pitch_joint"],
                "action_scale": [1.5, 2.5],
            }
        )

        actual = load_policy_action_scale(
            path,
            ["left_shoulder_pitch_joint", "neck_yaw_joint"],
        )

        self.assertEqual(actual, [2.5, 1.5])

    def test_rejects_joint_set_mismatch_instead_of_using_fallback_values(self):
        path = self.write_config(
            {
                "policy_joint_names": ["left_shoulder_pitch_joint"],
                "action_scale": [2.5],
            }
        )

        with self.assertRaisesRegex(ValueError, "missing=.*neck_yaw_joint"):
            load_policy_action_scale(
                path,
                ["left_shoulder_pitch_joint", "neck_yaw_joint"],
            )

    def test_rejects_duplicate_policy_joint_names(self):
        path = self.write_config(
            {
                "policy_joint_names": [
                    "left_shoulder_pitch_joint",
                    "left_shoulder_pitch_joint",
                ],
                "action_scale": [2.5, 1.5],
            }
        )

        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_policy_action_scale(path, ["left_shoulder_pitch_joint"])

    def test_rejects_non_finite_or_non_positive_scale(self):
        for value in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(value=value):
                path = self.write_config(
                    {
                        "policy_joint_names": ["left_shoulder_pitch_joint"],
                        "action_scale": [value],
                    }
                )
                with self.assertRaisesRegex(ValueError, "finite positive"):
                    load_policy_action_scale(path, ["left_shoulder_pitch_joint"])

    def test_deploy_values_are_resolved_by_joint_name(self):
        path = self.write_config(
            {
                "policy_joint_names": ["neck_yaw_joint", "left_ankle_pitch_joint"],
                "action_scale": [0.5, 0.25],
                "joint_kp": {"neck_.*": 5.4, ".*_ankle_pitch_joint": 21.4},
                "joint_kd": {"neck_.*": 0.86, ".*_ankle_pitch_joint": 2.73},
                "default_joint_pos": {"neck_.*": 0.1, ".*_ankle_pitch_joint": -0.2},
            }
        )

        actual = load_policy_deploy_config(
            path, ["left_ankle_pitch_joint", "neck_yaw_joint"]
        )

        self.assertEqual(actual.action_scale, [0.25, 0.5])
        self.assertEqual(actual.joint_kp, [21.4, 5.4])
        self.assertEqual(actual.joint_kd, [2.73, 0.86])
        self.assertEqual(actual.default_joint_pos, [-0.2, 0.1])

    def test_deploy_values_reject_missing_or_ambiguous_patterns(self):
        base = {
            "policy_joint_names": ["neck_yaw_joint"],
            "action_scale": [0.5],
            "joint_kd": {"neck_.*": 0.86},
            "default_joint_pos": {".*": 0.0},
        }
        for joint_kp, expected in (({}, "non-empty"), ({".*": 1.0, "neck_.*": 2.0}, "exactly once")):
            with self.subTest(joint_kp=joint_kp):
                path = self.write_config({**base, "joint_kp": joint_kp})
                with self.assertRaisesRegex(ValueError, expected):
                    load_policy_deploy_config(path, ["neck_yaw_joint"])


if __name__ == "__main__":
    unittest.main()
