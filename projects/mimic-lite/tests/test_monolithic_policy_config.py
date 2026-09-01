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

from monolithic_policy_config import load_policy_action_scale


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


if __name__ == "__main__":
    unittest.main()
