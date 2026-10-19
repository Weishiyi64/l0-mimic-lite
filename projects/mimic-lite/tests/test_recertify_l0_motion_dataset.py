"""CPU tests for compatible L0 motion-dataset recertification."""
from pathlib import Path
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from recertify_l0_motion_dataset import verify_range_widening


class RecertifyL0MotionDatasetTests(unittest.TestCase):
    def write(self, root: Path, name: str, joint_range: str, mass: str = "1") -> Path:
        path = root / name
        path.write_text(
            f'<mujoco><worldbody><body name="b"><inertial mass="{mass}" '
            f'pos="0 0 0" diaginertia="1 1 1"/><joint name="j" type="hinge" '
            f'range="{joint_range}"/></body></worldbody></mujoco>',
            encoding="utf-8",
        )
        return path

    def test_accepts_only_widened_joint_range(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self.write(root, "source.xml", "0 1")
            target = self.write(root, "target.xml", "0 2")
            self.assertEqual(verify_range_widening(source, target), [{
                "joint": "j", "source_range_rad": [0.0, 1.0],
                "target_range_rad": [0.0, 2.0],
            }])

    def test_rejects_narrowing_or_unrelated_change(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self.write(root, "source.xml", "0 1")
            narrowed = self.write(root, "narrowed.xml", ".1 1")
            changed = self.write(root, "changed.xml", "0 2", mass="2")
            with self.assertRaisesRegex(ValueError, "narrower"):
                verify_range_widening(source, narrowed)
            with self.assertRaisesRegex(ValueError, "attribute"):
                verify_range_widening(source, changed)


if __name__ == "__main__":
    unittest.main()
