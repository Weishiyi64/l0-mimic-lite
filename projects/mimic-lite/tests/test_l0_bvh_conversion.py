from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import mujoco
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import convert_l0_bvh_to_npz as converter


class L0BvhConversionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def fixture(self, names=None):
        names = names or [f'joint_{i:02}' for i in range(21)]
        bodies = ''.join(
            f'<body><joint name="{name}" axis="0 0 1" range="-1 1"/>'
            '<geom type="sphere" size="0.01" mass="0.1"/></body>'
            for name in names
        )
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><compiler angle="radian"/><worldbody><body pos="0 0 1">'
            '<freejoint/><geom name="foot" type="capsule" size="0.01" '
            'fromto="0 0 -0.99 0.01 0 -0.99"/>' + bodies + '</body></worldbody></mujoco>'
        )
        nodes = '\n'.join(
            f'JOINT {name}\n{{\nOFFSET 0 0 0\nCHANNELS 3 Xrotation Yrotation Zrotation\n}}'
            for name in names
        )
        # 25 Hz source: root x advances 1 cm and joint_00 turns 9 degrees per frame.
        rows = []
        for index in range(3):
            row = [index * 0.01, 0, 1, 0, 0, 0] + [0.] * 63
            row[8] = index * 9
            rows.append(' '.join(map(str, row)))
        path = self.directory / 'known_motion.bvh'
        path.write_text(
            'HIERARCHY\nROOT __0\n{\nOFFSET 0 0 0\nCHANNELS 0\n'
            'JOINT base\n{\nOFFSET 0 0 1\n'
            'CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation\n'
            + nodes + '\n}\n}\nMOTION\nFrames: 3\nFrame Time: 0.04\n'
            + '\n'.join(rows) + '\n', encoding='utf-8'
        )
        output = self.directory / 'output'
        (output / 'reports').mkdir(parents=True)
        return path, output, model, names

    def test_resampling_preserves_speed_units_joint_order_and_velocity(self):
        path, output, model, names = self.fixture()
        report = converter.convert(path, output, model, 'test-model', 50.)
        with np.load(output / 'known_motion.npz', allow_pickle=False) as data:
            self.assertEqual(data['qpos'].shape, (5, 28))
            self.assertEqual(data['qvel'].shape, (5, 27))
            self.assertEqual(data['joint_names'].tolist(), names)
            np.testing.assert_allclose(data['time_s'], [0, .02, .04, .06, .08])
            np.testing.assert_allclose(data['root_pos'][:, 0], np.arange(5) * .005, atol=1e-8)
            # Position channels already include OFFSET: root z stays 1, not 2.
            np.testing.assert_allclose(data['root_pos'][:, 2], 1, atol=1e-7)
            np.testing.assert_allclose(data['joint_pos'][:, 0], np.deg2rad(np.arange(5)*4.5), atol=1e-7)
            np.testing.assert_allclose(data['qvel'][:, 0], .25, atol=1e-7)
            np.testing.assert_allclose(data['joint_vel'][:, 0], np.deg2rad(225), atol=1e-6)
        self.assertEqual(report['warnings'], [])
        self.assertAlmostEqual(report['sampled_duration_s'], .08)
        self.assertFalse(report['joint_limits_clipped'])

    def test_rotation_uses_listed_intrinsic_channel_order(self):
        result = converter.rotation([[90, 90, 0]], ['Xrotation', 'Yrotation', 'Zrotation'])
        np.testing.assert_allclose(result, [[.5, .5, .5, .5]], atol=1e-12)

    def test_base_root_matches_identity_wrapper(self):
        path, output, model, _ = self.fixture()
        converter.convert(path, output, model, 'test-model', 50.)
        with np.load(output / 'known_motion.npz') as data:
            expected_qpos, expected_qvel = data['qpos'].copy(), data['qvel'].copy()
        path.write_text(path.read_text().replace(
            'ROOT __0\n{\nOFFSET 0 0 0\nCHANNELS 0\nJOINT base', 'ROOT base'
        ).replace('\n}\n}\nMOTION', '\n}\nMOTION'))
        report = converter.convert(path, output, model, 'test-model', 50.)
        with np.load(output / 'known_motion.npz') as data:
            np.testing.assert_array_equal(data['qpos'], expected_qpos)
            np.testing.assert_array_equal(data['qvel'], expected_qvel)
        self.assertEqual(report['root_convention'], 'base')

    def test_rejects_unknown_root_wrapper(self):
        path, output, model, _ = self.fixture()
        path.write_text(path.read_text().replace('ROOT __0', 'ROOT unknown'))
        with self.assertRaisesRegex(ValueError, 'expected ROOT base'):
            converter.convert(path, output, model, 'test-model', 50.)

    def test_known_elbow_spelling_alias_preserves_joint_order_and_angles(self):
        names = ['left_elbow_roll_joint'] + [f'joint_{i:02}' for i in range(1, 21)]
        path, output, model, _ = self.fixture(names)
        path.write_text(path.read_text().replace('JOINT left_elbow_roll_joint', 'JOINT left_eblow_roll_joint'))
        report = converter.convert(path, output, model, 'test-model', 50.)
        with np.load(output / 'known_motion.npz') as data:
            self.assertEqual(data['joint_names'].tolist(), names)
            np.testing.assert_allclose(data['joint_pos'][:, 0], np.deg2rad(np.arange(5)*4.5), atol=1e-7)
        self.assertEqual(report['joint_name_aliases'], {'left_eblow_roll_joint': 'left_elbow_roll_joint'})

    def test_rejects_conflicting_elbow_alias(self):
        names = ['left_elbow_roll_joint', 'left_eblow_roll_joint'] + [f'joint_{i:02}' for i in range(2, 21)]
        path, output, model, _ = self.fixture(names)
        with self.assertRaisesRegex(ValueError, 'ambiguous joint names'):
            converter.convert(path, output, model, 'test-model', 50.)

    def test_slerp_takes_shortest_path_across_quaternion_sign(self):
        angle = np.deg2rad(170) / 2
        quats = np.array([[np.cos(angle), 0, 0, np.sin(angle)],
                          [np.cos(angle), 0, 0, -np.sin(angle)]])
        midpoint = converter.slerp([.5], [0., 1.], quats)
        np.testing.assert_allclose(np.abs(midpoint), [[0, 0, 0, 1]], atol=1e-12)

    def test_rejects_non_finite_frame_time(self):
        path, _, _, _ = self.fixture()
        path.write_text(path.read_text().replace('Frame Time: 0.04', 'Frame Time: nan'))
        with self.assertRaisesRegex(ValueError, 'invalid frame time'):
            converter.parse(path)

    def test_reports_limits_without_clipping_source_angles(self):
        path, output, model, _ = self.fixture()
        model.jnt_range[1] = [-.1, .1]
        report = converter.convert(path, output, model, 'test-model', 50.)
        warning = next(w for w in report['warnings'] if w['kind'] == 'joint_limit_exceeded_preserved')
        self.assertEqual(warning['joint'], 'joint_00')
        self.assertAlmostEqual(warning['max_excess_deg'], 18 - np.rad2deg(.1))
        with np.load(output / 'known_motion.npz') as data:
            self.assertAlmostEqual(float(data['joint_pos'][-1, 0]), np.deg2rad(18), places=6)
        saved = json.loads((output / 'reports/known_motion.json').read_text())
        self.assertEqual(saved['warnings'], report['warnings'])

    def test_large_model_migration_height_shift_requires_explicit_limit(self):
        path, output, model, _ = self.fixture()
        # Move the exported root 0.1155 m lower relative to the model's feet,
        # matching the deliberate V2-to-V5 neutral-height migration.
        lines = path.read_text().splitlines()
        first_frame = next(i for i, line in enumerate(lines) if line.startswith('Frame Time:')) + 1
        for i in range(first_frame, len(lines)):
            values = lines[i].split()
            values[2] = str(float(values[2]) - .1155)
            lines[i] = ' '.join(values)
        path.write_text('\n'.join(lines) + '\n')
        with self.assertRaisesRegex(ValueError, 'max-root-z-shift'):
            converter.convert(path, output, model, 'test-model', 50.)
        report = converter.convert(
            path, output, model, 'test-model', 50., max_root_z_shift=.15
        )
        self.assertLessEqual(abs(report['root_z_alignment_m']), .15)
        self.assertEqual(report['max_root_z_shift_m'], .15)


if __name__ == '__main__':
    unittest.main()
