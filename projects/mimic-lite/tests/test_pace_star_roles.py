from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


MIMIC_LITE_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = MIMIC_LITE_ROOT / "mimic_lite" / "tasks" / "pace_star_roles.py"
SPEC = importlib.util.spec_from_file_location("pace_star_roles", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
pace_star_roles = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pace_star_roles
SPEC.loader.exec_module(pace_star_roles)


class PaceStarRoleTests(unittest.TestCase):
    """Validate the dependency-free Stage-II role-map contract."""

    def test_make_motion_clips_partitions_long_and_short_motions(self):
        clips = pace_star_roles.make_motion_clips(
            ["/motions/long.npz", "/motions/short.npz"],
            [25, 7],
            clip_steps=10,
        )

        self.assertEqual(
            [(clip.motion_id, clip.start_step, clip.end_step) for clip in clips],
            [(0, 0, 10), (0, 10, 20), (0, 20, 25), (1, 0, 7)],
        )

    def test_validate_role_payload_rebinds_motion_ids_by_path(self):
        clips = pace_star_roles.make_motion_clips(
            ["/motions/a.npz", "/motions/b.npz"], [10, 10], clip_steps=10
        )
        payload = {
            "format_version": 2,
            "mastered": [clips[0].clip_id],
            "challenging": [clips[1].clip_id],
            "clips": [
                {
                    "clip_id": clips[0].clip_id,
                    "motion_path": clips[0].motion_path,
                    "start_step": 0,
                    "end_step": 10,
                    "role": "mastered",
                },
                {
                    "clip_id": clips[1].clip_id,
                    "motion_path": clips[1].motion_path,
                    "start_step": 0,
                    "end_step": 10,
                    "role": "challenging",
                },
            ],
        }

        validated = pace_star_roles.validate_role_payload(
            payload,
            ["/motions/b.npz", "/motions/a.npz"],
            [10, 10],
        )

        self.assertEqual([clip.motion_id for clip in validated], [1, 0])

    def test_validate_role_payload_rejects_gaps(self):
        payload = {
            "format_version": 2,
            "clips": [
                {
                    "motion_path": "/motions/a.npz",
                    "start_step": 0,
                    "end_step": 4,
                    "role": "mastered",
                },
                {
                    "motion_path": "/motions/a.npz",
                    "start_step": 5,
                    "end_step": 10,
                    "role": "challenging",
                },
            ],
        }

        with self.assertRaisesRegex(ValueError, "gap or overlap"):
            pace_star_roles.validate_role_payload(
                payload, ["/motions/a.npz"], [10]
            )

    def test_validate_role_payload_requires_both_roles(self):
        clip = pace_star_roles.make_motion_clips(
            ["/motions/a.npz"], [10], clip_steps=10
        )[0]
        payload = {
            "format_version": 2,
            "clips": [
                {
                    "clip_id": clip.clip_id,
                    "motion_path": clip.motion_path,
                    "start_step": 0,
                    "end_step": 10,
                    "role": "mastered",
                }
            ],
        }

        with self.assertRaisesRegex(ValueError, "at least one mastered"):
            pace_star_roles.validate_role_payload(
                payload, ["/motions/a.npz"], [10]
            )

    def test_reason_balancing_gives_each_gate_equal_total_mass(self):
        clips = [
            pace_star_roles.MotionClip(
                "a", 0, "a", 0, 10, "challenging", ("completion_rate",)
            ),
            pace_star_roles.MotionClip(
                "b", 1, "b", 0, 10, "challenging", ("foot_endpoint_error",)
            ),
            pace_star_roles.MotionClip(
                "c", 2, "c", 0, 10, "challenging", ("foot_endpoint_error",)
            ),
            pace_star_roles.MotionClip(
                "d", 3, "d", 0, 10, "challenging", ("root_xy_error",)
            ),
        ]

        weights = pace_star_roles.reason_balanced_clip_weights(clips)

        self.assertAlmostEqual(weights[0], 1.0 / 3.0)
        self.assertAlmostEqual(weights[1] + weights[2], 1.0 / 3.0)
        self.assertAlmostEqual(weights[3], 1.0 / 3.0)


if __name__ == "__main__":
    unittest.main()
