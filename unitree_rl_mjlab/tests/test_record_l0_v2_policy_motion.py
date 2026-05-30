from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from unitree_rl_mjlab.scripts.record_l0_v2_policy_motion import (
  RecordedMotion,
  qpos_from_root_and_joints,
  root_state_from_components,
  save_recorded_motion_npz,
)


class RecordL0V2PolicyMotionTest(unittest.TestCase):
  def test_root_state_and_qpos_layouts_match_motion_npz_contract(self):
    root_pos = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    root_quat = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    root_lin_vel = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
    root_ang_vel = np.array([[0.4, 0.5, 0.6]], dtype=np.float32)
    joint_pos = np.arange(21, dtype=np.float32).reshape(1, 21)

    root_state = root_state_from_components(
      root_pos,
      root_quat,
      root_lin_vel,
      root_ang_vel,
    )
    qpos = qpos_from_root_and_joints(root_pos, root_quat, joint_pos)

    self.assertEqual(root_state.shape, (1, 13))
    self.assertEqual(qpos.shape, (1, 28))
    np.testing.assert_allclose(root_state[0, :3], root_pos[0])
    np.testing.assert_allclose(root_state[0, 3:7], root_quat[0])
    np.testing.assert_allclose(root_state[0, 7:10], root_lin_vel[0])
    np.testing.assert_allclose(root_state[0, 10:13], root_ang_vel[0])
    np.testing.assert_allclose(qpos[0, :3], root_pos[0])
    np.testing.assert_allclose(qpos[0, 3:7], root_quat[0])
    np.testing.assert_allclose(qpos[0, 7:], joint_pos[0])

  def test_save_recorded_motion_npz_writes_loader_compatible_fields(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      out_file = Path(tmpdir) / "recorded_policy_motion.npz"
      motion = RecordedMotion(
        fps=50.0,
        root_pos_w=np.zeros((2, 3), dtype=np.float32),
        root_quat_w=np.tile(
          np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
          (2, 1),
        ),
        root_lin_vel_w=np.ones((2, 3), dtype=np.float32),
        root_ang_vel_w=np.ones((2, 3), dtype=np.float32) * 2.0,
        joint_pos=np.ones((2, 21), dtype=np.float32) * 3.0,
        joint_vel=np.ones((2, 21), dtype=np.float32) * 4.0,
        body_pos_w=np.zeros((2, 22, 3), dtype=np.float32),
        body_quat_w=np.tile(
          np.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32),
          (2, 22, 1),
        ),
        body_lin_vel_w=np.ones((2, 22, 3), dtype=np.float32) * 5.0,
        body_ang_vel_w=np.ones((2, 22, 3), dtype=np.float32) * 6.0,
        joint_names=tuple(f"joint_{i}" for i in range(21)),
        body_names=tuple(f"body_{i}" for i in range(22)),
      )

      save_recorded_motion_npz(out_file, motion)
      data = np.load(out_file)

      required_keys = {
        "fps",
        "root_pos_w",
        "root_quat_w",
        "root_lin_vel_w",
        "root_ang_vel_w",
        "root_state_w",
        "qpos",
        "joint_pos",
        "joint_vel",
        "dof_pos",
        "dof_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
        "joint_names",
        "body_names",
        "quat_format",
        "joint_order",
        "body_order",
      }
      self.assertLessEqual(required_keys, set(data.files))
      self.assertEqual(data["qpos"].shape, (2, 28))
      self.assertEqual(data["root_state_w"].shape, (2, 13))
      self.assertEqual(data["body_pos_w"].shape, (2, 22, 3))
      np.testing.assert_allclose(data["dof_pos"], data["joint_pos"])
      np.testing.assert_allclose(data["dof_vel"], data["joint_vel"])
      self.assertEqual(str(data["quat_format"][0]), "wxyz")
      self.assertEqual(str(data["joint_order"][0]), "l0_v2_xml")
      self.assertEqual(str(data["body_order"][0]), "l0_v2_xml")


if __name__ == "__main__":
  unittest.main()
