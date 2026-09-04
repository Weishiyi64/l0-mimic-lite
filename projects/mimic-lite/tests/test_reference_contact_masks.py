import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import torch
from any4hdmi import BaseDataset

import active_adaptation as aa

aa.set_backend("mjlab")

from mimic_lite.tasks.multi_dataset import (
    MotionDatasetConfig,
    WeightedMultiMotionDataset,
    _load_reference_contact_masks,
    _resample_reference_contact_mask,
    load_motion_dataset_collection,
)
from mimic_lite.tasks.rewards.feet import (
    _normalized_airborne_contact_penalty,
    _reference_airborne_foot_mask,
    _reference_foot_contact_mask,
)


def _fake_dataset(path: Path, *, target_length: int) -> BaseDataset:
    return cast(
        BaseDataset,
        SimpleNamespace(
            body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
            joint_names=["joint"],
            motion_paths=[path],
            starts=torch.tensor([0], dtype=torch.long),
            ends=torch.tensor([target_length], dtype=torch.long),
            lengths=torch.tensor([target_length], dtype=torch.long),
            device=torch.device("cpu"),
            num_steps=target_length,
            num_motions=1,
            sample_id_span=1,
        ),
    )


def _save_motion(
    path: Path,
    *,
    source_length: int = 4,
    contact: np.ndarray | None = None,
    fps: float = 2.0,
) -> None:
    payload = {
        "joint_pos": np.zeros((source_length, 1), dtype=np.float32),
        "fps": np.asarray(fps, dtype=np.float32),
    }
    if contact is not None:
        payload["foot_contact"] = contact
    np.savez(path, **payload)


class ReferenceContactMaskTest(unittest.TestCase):
    def test_airborne_foot_mask_covers_single_support_and_flight(self):
        ref_contact = torch.tensor(
            [
                [True, True],
                [True, False],
                [False, True],
                [False, False],
                [False, False],
                [False, False],
            ]
        )
        ref_height = torch.tensor(
            [
                [0.08, 0.08],
                [0.08, 0.08],
                [0.08, 0.08],
                [0.08, 0.08],
                [0.01, 0.02],
                [0.08, 0.01],
            ]
        )

        result = _reference_airborne_foot_mask(
            ref_contact,
            ref_height,
            min_reference_height=0.03,
        )

        self.assertEqual(
            result.tolist(),
            [
                [False, False],
                [False, True],
                [True, False],
                [True, True],
                [False, False],
                [True, False],
            ],
        )

    def test_airborne_contact_penalty_is_normalized_by_active_feet(self):
        active_foot = torch.tensor(
            [
                [False, False],
                [False, True],
                [True, True],
                [True, True],
                [True, True],
            ]
        )
        robot_contact = torch.tensor(
            [
                [True, True],
                [True, True],
                [True, True],
                [True, False],
                [False, False],
            ]
        )

        result = _normalized_airborne_contact_penalty(
            active_foot,
            robot_contact,
        )

        torch.testing.assert_close(
            result,
            torch.tensor([[0.0], [1.0], [1.0], [0.5], [0.0]]),
        )

    def test_nearest_neighbor_resampling_preserves_binary_phases(self):
        source = np.asarray(
            [
                [1, 1],
                [1, 0],
                [1, 0],
                [0, 1],
            ],
            dtype=np.uint8,
        )

        result = _resample_reference_contact_mask(
            source,
            source_fps=2.0,
            target_fps=4.0,
            target_length=7,
        )

        self.assertEqual(result.dtype, torch.bool)
        self.assertEqual(
            result.tolist(),
            [
                [True, True],
                [True, False],
                [True, False],
                [True, False],
                [True, False],
                [False, True],
                [False, True],
            ],
        )

    def test_rejects_non_binary_contact_values(self):
        with self.assertRaisesRegex(ValueError, "only 0/1"):
            _resample_reference_contact_mask(
                np.asarray([[1, 2]], dtype=np.uint8),
                source_fps=50.0,
                target_fps=50.0,
                target_length=1,
            )

    def test_required_mask_rejects_missing_field(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "motion.npz"
            _save_motion(path)
            dataset = _fake_dataset(path, target_length=7)

            with self.assertRaisesRegex(KeyError, "required reference contact"):
                _load_reference_contact_masks(
                    [dataset], key="foot_contact", target_fps=4, required=True
                )

    def test_required_mask_rejects_source_length_mismatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "motion.npz"
            _save_motion(
                path,
                source_length=4,
                contact=np.ones((3, 2), dtype=np.uint8),
            )
            dataset = _fake_dataset(path, target_length=7)

            with self.assertRaisesRegex(ValueError, "source motion has 4 frames"):
                _load_reference_contact_masks(
                    [dataset], key="foot_contact", target_fps=4, required=True
                )

    def test_single_dataset_supports_required_contact_slices(self):
        contact = np.asarray(
            [[1, 1], [1, 0], [1, 0], [0, 1]], dtype=np.uint8
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "motion.npz"
            _save_motion(path, contact=contact)
            dataset = _fake_dataset(path, target_length=7)
            config = MotionDatasetConfig(
                name="single",
                path=str(path),
                weight=1.0,
                full_motion=True,
            )

            result = load_motion_dataset_collection(
                [config],
                create_dataset_fn=lambda *_args, **_kwargs: dataset,
                target_fps=4,
                num_envs=2,
                reference_contact_key="foot_contact",
                require_reference_contact_mask=True,
            )

            self.assertIsInstance(result, WeightedMultiMotionDataset)
            sliced = result.get_reference_foot_contact_slice(
                torch.tensor([0]),
                torch.tensor([0]),
                torch.tensor([0, 1, 5, 6]),
            )
            self.assertEqual(
                sliced.tolist(),
                [[[True, True], [True, False], [False, True], [False, True]]],
            )

    def test_required_contact_rejects_missing_key_before_loading(self):
        config = MotionDatasetConfig(
            name="single",
            path="unused",
            weight=1.0,
            full_motion=True,
        )

        with self.assertRaisesRegex(ValueError, "reference_contact_key is required"):
            load_motion_dataset_collection(
                [config],
                create_dataset_fn=lambda *_args, **_kwargs: self.fail(
                    "dataset loading should not run without the required key"
                ),
                target_fps=50,
                num_envs=1,
                require_reference_contact_mask=True,
            )

    def test_reward_reorders_labeled_contacts_by_body_name(self):
        command = SimpleNamespace(
            ref_foot_contact=torch.tensor([[True, False]]),
            reference_contact_body_names=[
                "right_ankle_roll_link",
                "left_ankle_roll_link",
            ],
            require_reference_contact_mask=True,
        )

        result = _reference_foot_contact_mask(
            command,
            ["left_ankle_roll_link", "right_ankle_roll_link"],
            torch.zeros((1, 2)),
            torch.zeros((1, 2, 3)),
            0.015,
            0.25,
        )

        self.assertEqual(result.tolist(), [[False, True]])

    def test_required_reward_rejects_kinematic_fallback(self):
        command = SimpleNamespace(
            ref_foot_contact=None,
            reference_contact_body_names=[
                "left_ankle_roll_link",
                "right_ankle_roll_link",
            ],
            require_reference_contact_mask=True,
        )

        with self.assertRaisesRegex(RuntimeError, "required motion reference"):
            _reference_foot_contact_mask(
                command,
                ["left_ankle_roll_link", "right_ankle_roll_link"],
                torch.zeros((1, 2)),
                torch.zeros((1, 2, 3)),
                0.015,
                0.25,
            )


if __name__ == "__main__":
    unittest.main()
