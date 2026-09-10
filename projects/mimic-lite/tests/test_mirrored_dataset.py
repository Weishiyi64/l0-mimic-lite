import unittest
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from any4hdmi import MotionData
from any4hdmi.dataset.full import FullMotionDataset
import active_adaptation as aa

aa.set_backend("mjlab")

from mimic_lite.tasks.mirrored_dataset import MirroredMotionDataset
from mimic_lite.tasks.multi_dataset import MotionDatasetConfig, WeightedMultiMotionDataset
from mimic_lite.tasks.pace_star_roles import make_clip_id


JOINTS = ["right_knee_joint", "left_hip_roll_joint", "left_knee_joint", "right_hip_roll_joint"]
BODIES = ["right_knee_link", "base_link", "left_knee_link"]
JM = {"left_knee_joint": (1, "right_knee_joint"), "right_knee_joint": (1, "left_knee_joint"),
      "left_hip_roll_joint": (-1, "right_hip_roll_joint"), "right_hip_roll_joint": (-1, "left_hip_roll_joint")}
BM = {"base_link": "base_link", "left_knee_link": "right_knee_link", "right_knee_link": "left_knee_link"}


def source_dataset(prefix="a", num_envs=32):
    generator = torch.Generator().manual_seed(123)
    q = torch.randn(7, 3, 4, generator=generator)
    q /= q.norm(dim=-1, keepdim=True)
    data = MotionData(
        motion_id=torch.tensor([0, 0, 0, 1, 1, 1, 1]),
        step=torch.tensor([0, 1, 2, 0, 1, 2, 3]),
        body_pos_w=torch.randn(7, 3, 3, generator=generator),
        body_lin_vel_w=torch.randn(7, 3, 3, generator=generator),
        body_quat_w=q,
        body_ang_vel_w=torch.randn(7, 3, 3, generator=generator),
        joint_pos=torch.randn(7, 4, generator=generator),
        joint_vel=torch.randn(7, 4, generator=generator),
        batch_size=[7], device="cpu",
    )
    return FullMotionDataset(body_names=BODIES, joint_names=JOINTS,
                             motion_paths=[Path(f"/{prefix}_0.npz"), Path(f"/{prefix}_1.npz")],
                             starts=[0, 3], ends=[3, 7], data=data, num_envs=num_envs)


def augment(source):
    return MirroredMotionDataset(source, num_envs=32, joint_mapping=JM, body_mapping=BM)


class MirroredDatasetTest(unittest.TestCase):
    def setUp(self):
        self.source = source_dataset()
        self.dataset = augment(self.source)

    def test_double_entries_frames_and_preserve_original_values(self):
        self.assertEqual(self.dataset.num_motions, 4)
        self.assertEqual(self.dataset.num_steps, 14)
        self.assertEqual(self.dataset.motion_paths[:2], self.source.motion_paths)
        self.assertEqual(self.dataset.lengths.tolist(), [3, 4, 3, 4])
        ids, starts, offsets = torch.tensor([0, 1]), torch.tensor([0, 3]), torch.tensor([-8, 0, 4])
        a, b = self.source.get_slice(ids, starts, offsets), self.dataset.get_slice(ids, starts, offsets)
        for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w", "motion_id", "step"):
            torch.testing.assert_close(getattr(a, key), getattr(b, key), rtol=0, atol=0)
        b.joint_pos.zero_()
        self.assertTrue(torch.any(self.source.data.joint_pos != 0))

    def test_named_joint_body_velocity_and_quaternion_reflection(self):
        args = (torch.tensor([0]), torch.tensor([0, 1, 2]))
        original = self.dataset.get_slice(torch.tensor([0]), *args)
        mirrored = self.dataset.get_slice(torch.tensor([2]), *args)
        for key in ("joint_pos", "joint_vel"):
            a, b = getattr(original, key), getattr(mirrored, key)
            torch.testing.assert_close(b[..., 2], a[..., 0])
            torch.testing.assert_close(b[..., 1], -a[..., 3])
        for key, signs in (("body_pos_w", [1, -1, 1]), ("body_lin_vel_w", [1, -1, 1]),
                           ("body_ang_vel_w", [-1, 1, -1]), ("body_quat_w", [1, -1, 1, -1])):
            torch.testing.assert_close(getattr(mirrored, key), getattr(original, key)[..., [2, 1, 0], :] * torch.tensor(signs))
        self.assertEqual(mirrored.motion_id.tolist(), [[2, 2, 2]])
        torch.testing.assert_close(mirrored.body_quat_w.norm(dim=-1), torch.ones(1, 3, 3))

    def test_double_mirror_restores_values(self):
        mirrored = self.dataset.get_slice(torch.tensor([2, 3]), torch.tensor([0, 0]), torch.tensor([0]))
        # Build a physical two-frame dataset from the mirror outputs, then reflect again.
        data = mirrored.squeeze(1).clone()
        data.motion_id = torch.tensor([0, 1])
        twice_source = FullMotionDataset(body_names=BODIES, joint_names=JOINTS, motion_paths=[Path('/x'), Path('/y')],
                                        starts=[0, 1], ends=[1, 2], data=data, num_envs=32)
        twice = augment(twice_source).get_slice(torch.tensor([2, 3]), torch.tensor([0, 0]), torch.tensor([0]))
        original = self.source.get_slice(torch.tensor([0, 1]), torch.tensor([0, 0]), torch.tensor([0]))
        for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
            torch.testing.assert_close(getattr(twice, key), getattr(original, key), rtol=0, atol=0)

    def test_contact_swap_and_clamped_history(self):
        self.source.reference_foot_contact = torch.tensor([[1, 0], [0, 1], [0, 0], [1, 1], [0, 1], [1, 0], [0, 0]], dtype=torch.bool)
        ds = augment(self.source)
        result = ds.get_reference_foot_contact_slice(torch.tensor([0, 2]), torch.tensor([0, 0]), torch.tensor([-8, 0, 1, 8]))
        torch.testing.assert_close(result[1], result[0].flip(-1))
        self.assertEqual(result[0].tolist(), [[True, False], [True, False], [False, True], [False, False]])

    def test_mirror_id_survives_rewind_and_forced_selection(self):
        ids = torch.tensor([0, 1])
        self.dataset.set_motion_state(ids, torch.tensor([2, 3]), torch.tensor([3, 4]))
        sample = self.dataset.sample_motion(ids, terminated_t=torch.tensor([2, 3]), rewind_mask=torch.tensor([True, True]), rewind_steps=torch.tensor([1, 1]))
        self.assertEqual(sample.motion_id.tolist(), [2, 3])
        self.assertEqual(sample.start_t.tolist(), [1, 2])
        found = set()
        for _ in range(20):
            sample = self.dataset.sample_motion(torch.arange(32), terminated_t=torch.zeros(32, dtype=torch.long), rewind_mask=torch.zeros(32, dtype=torch.bool), rewind_steps=torch.ones(32, dtype=torch.long))
            found.update(sample.motion_id.tolist())
        self.assertEqual(found, {0, 1, 2, 3})

    def test_dataset_family_weights_are_preserved_for_both_copies(self):
        source = WeightedMultiMotionDataset(
            motion_cfgs=[MotionDatasetConfig('a', '/a', 0.8, True), MotionDatasetConfig('b', '/b', 0.2, True)],
            datasets=[source_dataset('a'), source_dataset('b')], num_envs=32, target_fps=50)
        ds = augment(source)
        torch.testing.assert_close(ds._motion_probs[:4], ds._motion_probs[4:])
        self.assertAlmostEqual(float(ds._motion_probs[:2].sum() + ds._motion_probs[4:6].sum()), 0.8, places=6)

    def test_role_clips_double_and_keep_independent_ids(self):
        clips = [{'motion_path': str(p), 'start_step': 0, 'end_step': int(n), 'role': role}
                 for p, n, role in zip(self.source.motion_paths, self.source.lengths, ('mastered', 'challenging'))]
        payload = {'format_version': 2, 'clips': clips}
        result = self.dataset.validate_role_clips(payload)
        self.assertEqual([c.motion_id for c in result], [0, 1, 2, 3])
        self.assertEqual([c.role for c in result], ['mastered', 'challenging'] * 2)
        self.assertEqual(len({c.clip_id for c in result}), 4)
        # Expanded, independently classified role maps take precedence over inheritance.
        expanded = [{'motion_path': c.motion_path, 'start_step': c.start_step, 'end_step': c.end_step,
                     'clip_id': make_clip_id(c.motion_path, c.start_step, c.end_step),
                     'role': 'challenging' if c.motion_id >= 2 else c.role} for c in result]
        measured = self.dataset.validate_role_clips({'format_version': 2, 'clips': expanded})
        self.assertEqual([c.role for c in measured], ['mastered', 'challenging', 'challenging', 'challenging'])

    def test_invalid_mapping_rejected(self):
        with self.assertRaisesRegex(ValueError, 'reciprocal'):
            MirroredMotionDataset(self.source, num_envs=32, joint_mapping={**JM, 'left_knee_joint': (-1, 'right_knee_joint')}, body_mapping=BM)

    def test_stage2_switch_preserves_off_path_and_doubles_live_pace_indices(self):
        from mimic_lite.tasks.command import HybridRandomJointTracking
        from mimic_lite.tasks.progressive_l0 import ProgressiveL0Tracking
        source = self.source
        env = SimpleNamespace(num_envs=32, device=torch.device('cpu'), step_dt=0.02)

        def initialize(command, env, **kwargs):
            command.env = env
            command.dataset = source
            command.use_motion_upper_body = False
            command.asset = SimpleNamespace(cfg=SimpleNamespace(joint_symmetry_mapping=JM, spatial_symmetry_mapping=BM))
            command.motion_ids = torch.zeros(32, dtype=torch.long)
            command.motion_len = torch.zeros(32, dtype=torch.long)
            command.t = torch.zeros(32, dtype=torch.long)
            command.success_horizon = torch.zeros(32, dtype=torch.long)

        with patch.object(HybridRandomJointTracking, '__init__', initialize):
            off = ProgressiveL0Tracking(env)
            on = ProgressiveL0Tracking(env, reference_mirror_augmentation=True)
        self.assertIs(off.dataset, source)
        self.assertEqual(off._difficulty_scores.numel(), 2)
        self.assertEqual(on._difficulty_scores.numel(), 4)
        self.assertEqual(on._mastered_clips[:, 0].tolist(), [0, 1, 2, 3])
        self.assertEqual(on._challenging_clips[:, 0].tolist(), [0, 1, 2, 3])
        on._set_dataset_state(torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([0, 1]))
        self.assertEqual(on.motion_ids[:2].tolist(), [2, 3])
        self.assertEqual(on.dataset._env_motion_id[:2].tolist(), [2, 3])

    def test_l0_mirror_matches_actual_mujoco_forward_kinematics(self):
        import mujoco
        from mimic_lite.assets.l0_v2 import L0_V2_CFG, L0_V2_MJCF
        model = mujoco.MjModel.from_xml_path(str(L0_V2_MJCF))
        original, mirrored = mujoco.MjData(model), mujoco.MjData(model)
        rng = np.random.default_rng(42)
        joints = list(L0_V2_CFG.joint_symmetry_mapping)
        addresses = {name: model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)] for name in joints}
        for _ in range(12):
            original.qpos[:3] = rng.normal(size=3)
            quat = rng.normal(size=4)
            original.qpos[3:7] = quat / np.linalg.norm(quat)
            for address in addresses.values():
                original.qpos[address] = rng.uniform(-0.5, 0.5)
            mirrored.qpos[:] = original.qpos
            mirrored.qpos[:3] *= [1, -1, 1]
            mirrored.qpos[3:7] *= [1, -1, 1, -1]
            for name, (sign, partner) in L0_V2_CFG.joint_symmetry_mapping.items():
                mirrored.qpos[addresses[name]] = sign * original.qpos[addresses[partner]]
            mujoco.mj_forward(model, original)
            mujoco.mj_forward(model, mirrored)
            for name, partner in L0_V2_CFG.spatial_symmetry_mapping.items():
                if name != 'base_link' and not any(part in name for part in ('hip_', 'knee_', 'ankle_')):
                    continue
                i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
                j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, partner)
                np.testing.assert_allclose(mirrored.xpos[i], original.xpos[j] * [1, -1, 1], atol=1e-7)
                expected_quat = original.xquat[j] * [1, -1, 1, -1]
                self.assertAlmostEqual(abs(float(mirrored.xquat[i] @ expected_quat)), 1.0, places=7)


if __name__ == '__main__':
    unittest.main()
