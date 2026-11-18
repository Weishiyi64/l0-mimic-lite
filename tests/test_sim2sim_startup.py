"""Check reset ranges, velocity frames, and reproducibility in real MuJoCo."""
import unittest
import numpy as np
import mujoco
from scripts.sim2sim_l0 import apply_training_startup_perturbation, XML_PATH, JOINT_ORDER_MJ


class StartupResetTest(unittest.TestCase):
    def test_training_ranges_and_world_angular_velocity(self):
        model = mujoco.MjModel.from_xml_path(XML_PATH)
        data = mujoco.MjData(model)
        report = apply_training_startup_perturbation(model, data, seed=42)
        np.testing.assert_array_equal(data.qpos[:2], np.zeros(2))
        np.testing.assert_array_equal(data.qpos[3:7], [1., 0., 0., 0.])
        self.assertAlmostEqual(data.qpos[2], .4533577082)
        self.assertEqual(report['yaw'], 0.)
        v = np.array(report['velocity_world'])
        self.assertTrue((abs(v[:3]) <= .5).all())
        self.assertTrue(-.8 <= v[4] <= .5)
        self.assertTrue((abs(v[[3, 5]]) <= .5).all())
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, data.qpos[3:7])
        np.testing.assert_allclose(rotation.reshape(3, 3) @ data.qvel[3:6], v[3:], atol=1e-12)
        np.testing.assert_allclose(data.qvel[:3], v[:3])
        for name in JOINT_ORDER_MJ[:12]:
            joint = model.joint(name)
            lower, upper = model.jnt_range[joint.id]
            mid, half = .5*(lower+upper), .95*.5*(upper-lower)
            self.assertTrue(mid-half <= data.qpos[joint.qposadr[0]] <= mid+half)
        self.assertTrue(np.isfinite(data.qpos).all())
        self.assertTrue((data.qvel[6:] == 0).all())

    def test_root_only_preserves_root_disturbance_and_uses_clean_joint_pose(self):
        model = mujoco.MjModel.from_xml_path(XML_PATH)
        a, b = mujoco.MjData(model), mujoco.MjData(model)
        apply_training_startup_perturbation(model, a, seed=1)
        apply_training_startup_perturbation(model, b, seed=1, randomize_joints=False)
        np.testing.assert_array_equal(a.qpos[:7], b.qpos[:7])
        np.testing.assert_array_equal(a.qvel[:6], b.qvel[:6])
        np.testing.assert_array_equal(b.qpos[7:19], np.zeros(12))

    def test_seed_repeats_complete_initial_state(self):
        model = mujoco.MjModel.from_xml_path(XML_PATH)
        a, b = mujoco.MjData(model), mujoco.MjData(model)
        apply_training_startup_perturbation(model, a, seed=12)
        b.qpos[:] = 3.
        b.qvel[:] = 5.
        apply_training_startup_perturbation(model, b, seed=12)
        np.testing.assert_array_equal(a.qpos, b.qpos)
        np.testing.assert_array_equal(a.qvel, b.qvel)
        apply_training_startup_perturbation(model, b, seed=13)
        self.assertFalse(np.array_equal(a.qvel, b.qvel))


if __name__ == '__main__':
    unittest.main()
