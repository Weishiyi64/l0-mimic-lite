"""CPU checks for the direct L0 V5 NPZ MuJoCo viewer."""
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "projects/mimic-lite/scripts"
sys.path.insert(0, str(SCRIPTS))
import view_l0_npz_mujoco as viewer


class ViewL0NpzMujocoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = ROOT / "l0_v5_description/mjcf/l0.xml"
        cls.model = mujoco.MjModel.from_xml_path(str(cls.model_path))

    def test_current_model_and_all_nine_motions_validate(self):
        ranges = viewer.validate_model(self.model)
        self.assertEqual(set(ranges), set(viewer.KNEE_NAMES))
        for value in ranges.values():
            np.testing.assert_allclose(value, [0.0, 135.0], atol=1e-6)
        names, _ = viewer.joint_qpos_addresses(self.model)
        paths = viewer.discover_motions(ROOT / "dataset/new emotions", [])
        self.assertEqual(len(paths), 9)
        for path in paths:
            motion = viewer.load_motion(path, viewer.sha256(self.model_path), names)
            self.assertEqual(motion["joint_pos_model_order"].shape, (len(motion["qpos"]), 21))

    def test_frame_is_written_by_joint_name_mapping(self):
        names, addresses = viewer.joint_qpos_addresses(self.model)
        path = viewer.discover_motions(ROOT / "dataset/new emotions", ["L0_Approve_24"])[0]
        motion = viewer.load_motion(path, viewer.sha256(self.model_path), names)
        data = mujoco.MjData(self.model)
        viewer.set_frame(
            self.model, data, motion, 10,
            viewer.free_joint_qpos_address(self.model), addresses,
        )
        np.testing.assert_array_equal(data.qpos[addresses], motion["joint_pos_model_order"][10])
        np.testing.assert_array_equal(data.qpos[:7], motion["qpos"][10, :7])


if __name__ == "__main__":
    unittest.main()
