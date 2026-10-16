from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np


DEPLOY_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "deploy"
sys.path.insert(0, str(DEPLOY_SCRIPTS))

from export_motion_to_onnx import reorder_joint_outputs


class MotionOnnxExportTests(unittest.TestCase):
    def test_reorders_joint_fields_to_policy_abi_without_touching_bodies(self):
        body = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
        arrays = {
            "joint_pos": np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
            "joint_vel": np.array([[7, 8, 9], [10, 11, 12]], dtype=np.float32),
            "body_pos_w": body,
        }
        actual = reorder_joint_outputs(arrays, ["neck", "left", "right"], ["left", "right", "neck"])
        np.testing.assert_array_equal(actual["joint_pos"], [[2, 3, 1], [5, 6, 4]])
        np.testing.assert_array_equal(actual["joint_vel"], [[8, 9, 7], [11, 12, 10]])
        self.assertIs(actual["body_pos_w"], body)

    def test_rejects_joint_set_mismatch(self):
        arrays = {
            "joint_pos": np.zeros((1, 2), dtype=np.float32),
            "joint_vel": np.zeros((1, 2), dtype=np.float32),
        }
        with self.assertRaisesRegex(ValueError, "joint sets differ"):
            reorder_joint_outputs(arrays, ["left", "right"], ["left", "neck"])


if __name__ == "__main__":
    unittest.main()
