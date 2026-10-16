"""V5 dynamics, WBC-PD compatibility and rollback contracts."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch


PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]
sys.path[:0] = [str(PROJECT), str(REPO)]

import active_adaptation as aa

if not aa._BACKEND_SET:
    aa.set_backend("mjlab")

from mimic_lite.assets.l0_v2 import L0_V2_JOINT_NAMES
from mimic_lite.assets.l0_v5 import (
    L0_V5_MJCF,
    L0_V5_WBC_PD_CFG,
    L0_V5_ZERO_UPPER_PD_CFG,
    MOTOR_SPECS,
    MOTOR_TABLES,
)
from mimic_lite.assets.tn_actuator import interpolate_tn_torque


class L0V5AssetTests(unittest.TestCase):
    def test_default_and_rollback_change_only_upper_pd(self):
        compatible = L0_V5_WBC_PD_CFG.actuators
        rollback = L0_V5_ZERO_UPPER_PD_CFG.actuators
        self.assertEqual(set(compatible), set(rollback))
        for name in compatible:
            left, right = compatible[name], rollback[name]
            for field in ("effort_limit", "velocity_limit", "armature", "friction"):
                self.assertEqual(getattr(left, field), getattr(right, field))
            if name in {"shoulder", "elbow", "neck"}:
                self.assertGreater(left.stiffness, 0.0)
                self.assertGreater(left.damping, 0.0)
                self.assertEqual((right.stiffness, right.damping), (0.0, 0.0))
            else:
                self.assertEqual((left.stiffness, left.damping),
                                 (right.stiffness, right.damping))

    def test_v5_model_and_policy_abi(self):
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(L0_V5_MJCF))
        names = [model.joint(index).name for index in range(model.njnt)
                 if model.jnt_type[index] != mujoco.mjtJoint.mjJNT_FREE]
        self.assertEqual(set(names), set(L0_V2_JOINT_NAMES))
        self.assertEqual(L0_V5_WBC_PD_CFG.joint_names_simulation,
                         L0_V2_JOINT_NAMES)
        for actuator in L0_V5_WBC_PD_CFG.actuators.values():
            self.assertIn(actuator.effort_limit,
                          {spec["effort"] for spec in MOTOR_SPECS.values()})

    def test_mjlab_runtime_asset_retains_v5_mjcf_source(self):
        runtime_cfg = L0_V5_WBC_PD_CFG.mjlab()
        self.assertEqual(Path(runtime_cfg.source_mjcf_path), L0_V5_MJCF)

    def test_terminal_tn_drop_is_zero_and_finite(self):
        for table in MOTOR_TABLES.values():
            speed = torch.tensor(
                [table.max_speed - 1e-7, table.max_speed, table.max_speed + 1e-7]
            )
            torque = interpolate_tn_torque(speed, table)
            self.assertTrue(torch.isfinite(torque).all())
            self.assertGreaterEqual(float(torque[0]), 0.0)
            torch.testing.assert_close(torque[1:], torch.zeros(2))


if __name__ == "__main__":
    unittest.main()
