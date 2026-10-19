"""CPU regression for terminal deceleration and hold generation."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "projects/mimic-lite/scripts"
sys.path.insert(0, str(SCRIPTS))
import smooth_l0_npz_terminal as terminal


class SmoothL0NpzTerminalTests(unittest.TestCase):
    def test_preserves_prefix_and_final_pose_and_adds_zero_velocity_hold(self):
        source = ROOT / "dataset/new emotions/L0_angry_new_1/L0_angry_new_1.npz"
        model = ROOT / "l0_v5_description/mjcf/l0.xml"
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "motion.npz"
            report = terminal.smooth(source, output, model, 0.5, 1.0, 1.0)
            with np.load(source, allow_pickle=False) as before, np.load(output, allow_pickle=False) as after:
                start = report["decel_start_frame"]
                np.testing.assert_array_equal(after["qpos"][:start + 1], before["qpos"][:start + 1])
                np.testing.assert_array_equal(after["qpos"][-1], before["qpos"][-1])
                np.testing.assert_array_equal(after["qpos"][-50:], np.repeat(before["qpos"][-1][None], 50, axis=0))
                np.testing.assert_array_equal(after["qvel"][-51:], 0.0)
                self.assertEqual(len(after["qpos"]), len(before["qpos"]) + 75)
                self.assertEqual(after["model_xml_sha256"].item(), before["model_xml_sha256"].item())


if __name__ == "__main__":
    unittest.main()
