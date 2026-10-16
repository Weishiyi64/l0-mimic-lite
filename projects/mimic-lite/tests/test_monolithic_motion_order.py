from __future__ import annotations

from pathlib import Path
import sys
import unittest


DEPLOY_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "deploy"
if str(DEPLOY_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(DEPLOY_SCRIPTS))

from build_monolithic_robot_policy import joint_reorder_indices


class MonolithicMotionOrderTests(unittest.TestCase):
    def test_motion_order_is_mapped_by_name(self):
        self.assertEqual(
            joint_reorder_indices(["joint_c", "joint_a", "joint_b"], ("joint_a", "joint_b", "joint_c")),
            [1, 2, 0],
        )

    def test_rejects_duplicate_or_mismatched_joint_sets(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            joint_reorder_indices(["joint_a", "joint_a"], ("joint_a", "joint_b"))
        with self.assertRaisesRegex(ValueError, "missing=.*joint_b"):
            joint_reorder_indices(["joint_a", "joint_c"], ("joint_a", "joint_b"))


if __name__ == "__main__":
    unittest.main()
