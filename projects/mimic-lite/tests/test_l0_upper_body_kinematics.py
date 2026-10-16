"""Upper-body FK must follow the selected robot MJCF, including V5 offsets."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np
import torch


PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]
sys.path[:0] = [str(PROJECT), str(REPO)]

import active_adaptation as aa

if not aa._BACKEND_SET:
    aa.set_backend("mjlab")

from mimic_lite.assets.l0_upper_body_kinematics import (
    load_l0_upper_body_kinematics,
)
from mimic_lite.assets.l0_v2 import L0_V2_MJCF
from mimic_lite.assets.l0_v5 import L0_V5_MJCF
from mimic_lite.tasks.rewards.track import (
    fk_l0_elbow_roll_pose,
    fk_l0_neck_roll_pose,
)


ARM_JOINT_NAMES = (
    ("left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_roll_joint"),
    ("right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_roll_joint"),
)
NECK_JOINT_NAMES = ("neck_yaw_joint", "neck_pitch_joint", "neck_roll_joint")


def _joint_qpos_address(model: mujoco.MjModel, name: str) -> int:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if joint_id < 0:
        raise ValueError(name)
    return int(model.jnt_qposadr[joint_id])


def _body_pose(data: mujoco.MjData, model: mujoco.MjModel, name: str):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id < 0:
        raise ValueError(name)
    return data.xpos[body_id].copy(), data.xquat[body_id].copy()


class L0UpperBodyKinematicsTests(unittest.TestCase):
    def assert_quaternion_close(self, actual: np.ndarray, expected: np.ndarray):
        actual = actual / np.linalg.norm(actual)
        expected = expected / np.linalg.norm(expected)
        self.assertAlmostEqual(abs(float(np.dot(actual, expected))), 1.0, places=10)

    def test_fk_matches_mujoco_for_v2_and_v5(self):
        root_pos = np.asarray([0.31, -0.17, 0.83], dtype=np.float64)
        root_quat = np.asarray([0.91, 0.13, -0.22, 0.31], dtype=np.float64)
        root_quat /= np.linalg.norm(root_quat)
        arm_joints = np.asarray(
            [[0.41, -0.27, 0.33], [-0.36, 0.24, -0.29]], dtype=np.float64
        )
        neck_joints = np.asarray([0.19, -0.21, 0.17], dtype=np.float64)

        for mjcf_path in (L0_V2_MJCF, L0_V5_MJCF):
            with self.subTest(mjcf_path=mjcf_path):
                model = mujoco.MjModel.from_xml_path(str(mjcf_path))
                data = mujoco.MjData(model)
                data.qpos[:3] = root_pos
                data.qpos[3:7] = root_quat
                for side_index, names in enumerate(ARM_JOINT_NAMES):
                    for joint_index, name in enumerate(names):
                        data.qpos[_joint_qpos_address(model, name)] = arm_joints[
                            side_index, joint_index
                        ]
                for joint_index, name in enumerate(NECK_JOINT_NAMES):
                    data.qpos[_joint_qpos_address(model, name)] = neck_joints[joint_index]
                mujoco.mj_forward(model, data)

                kinematics = load_l0_upper_body_kinematics(mjcf_path)
                elbow_pos, elbow_quat = fk_l0_elbow_roll_pose(
                    torch.from_numpy(root_pos[None]),
                    torch.from_numpy(root_quat[None]),
                    torch.from_numpy(arm_joints[None]),
                    kinematics,
                )
                neck_pos, neck_quat = fk_l0_neck_roll_pose(
                    torch.from_numpy(root_pos[None]),
                    torch.from_numpy(root_quat[None]),
                    torch.from_numpy(neck_joints[None]),
                    kinematics,
                )

                for side_index, side in enumerate(("left", "right")):
                    expected_pos, expected_quat = _body_pose(
                        data, model, f"{side}_elbow_roll_link"
                    )
                    np.testing.assert_allclose(
                        elbow_pos[0, side_index].numpy(), expected_pos, atol=1e-10
                    )
                    self.assert_quaternion_close(
                        elbow_quat[0, side_index].numpy(), expected_quat
                    )
                expected_pos, expected_quat = _body_pose(
                    data, model, "neck_roll_link"
                )
                np.testing.assert_allclose(neck_pos[0].numpy(), expected_pos, atol=1e-10)
                self.assert_quaternion_close(neck_quat[0].numpy(), expected_quat)

    def test_v5_endpoint_offsets_come_from_v5_collision_geometry(self):
        kinematics = load_l0_upper_body_kinematics(L0_V5_MJCF)
        np.testing.assert_allclose(
            kinematics.endpoint_offset,
            ((0.0, 0.075, 0.0), (0.0, -0.075, 0.0)),
            atol=0.0,
        )


if __name__ == "__main__":
    unittest.main()
