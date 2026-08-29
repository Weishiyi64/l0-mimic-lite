from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import torch

MIMIC = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MODULE_PATH = MIMIC / "mimic_lite" / "tasks" / "rewards" / "foot_endpoints.py"
SPEC = importlib.util.spec_from_file_location("foot_endpoints", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
foot_endpoints = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = foot_endpoints
SPEC.loader.exec_module(foot_endpoints)


class FootEndpointTests(unittest.TestCase):
    def test_identity_quat_uses_lowest_capsule_z(self):
        pos = torch.tensor([[[0.0, 0.0, 0.034], [0.0, 0.0, 0.12]]])
        quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]])
        offsets = foot_endpoints.l0_foot_sole_offsets("cpu", torch.float32)
        height = foot_endpoints.foot_sole_height_w(pos, quat, offsets)
        self.assertAlmostEqual(float(height[0, 0]), 0.034 - 0.026, places=5)
        self.assertAlmostEqual(float(height[0, 1]), 0.12 - 0.026, places=5)

    def test_contact_mask_keeps_planted_and_swing_separate(self):
        height = torch.tensor([[0.008, 0.087]])
        vel = torch.zeros(1, 2, 3)
        contact = foot_endpoints.reference_foot_contact_mask(height, vel, 0.015, 0.25)
        self.assertTrue(bool(contact[0, 0]))
        self.assertFalse(bool(contact[0, 1]))

    def test_polygon_distance_is_zero_throughout_support_area(self):
        offsets = foot_endpoints.l0_foot_support_polygon_offsets(
            "cpu",
            torch.float32,
        )
        polygon = offsets[:, :2].unsqueeze(0)
        points = torch.tensor(
            [
                [0.0, 0.0],
                [0.059, 0.029],
                [-0.074, -0.029],
            ]
        )
        polygons = polygon.expand(points.shape[0], -1, -1)
        distance = foot_endpoints.point_to_convex_polygon_distance_2d(
            points,
            polygons,
        )
        torch.testing.assert_close(distance, torch.zeros_like(distance))

    def test_polygon_distance_measures_only_outside_error(self):
        polygon = torch.tensor(
            [[
                [0.060, 0.030],
                [0.060, -0.030],
                [-0.075, -0.030],
                [-0.075, 0.030],
            ]]
        ).expand(3, -1, -1)
        points = torch.tensor(
            [
                [0.080, 0.000],
                [0.000, 0.050],
                [0.080, 0.050],
            ]
        )
        distance = foot_endpoints.point_to_convex_polygon_distance_2d(
            points,
            polygon,
        )
        expected = torch.tensor([0.020, 0.020, (0.02**2 + 0.02**2) ** 0.5])
        torch.testing.assert_close(distance, expected)

    def test_polygon_distance_accepts_counter_clockwise_vertices(self):
        clockwise = torch.tensor(
            [[[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]]]
        )
        counter_clockwise = torch.flip(clockwise, dims=(-2,))
        point = torch.tensor([[0.25, -0.5]])
        clockwise_distance = foot_endpoints.point_to_convex_polygon_distance_2d(
            point,
            clockwise,
        )
        counter_clockwise_distance = (
            foot_endpoints.point_to_convex_polygon_distance_2d(
                point,
                counter_clockwise,
            )
        )
        torch.testing.assert_close(clockwise_distance, counter_clockwise_distance)
        torch.testing.assert_close(clockwise_distance, torch.zeros_like(clockwise_distance))


if __name__ == "__main__":
    unittest.main()
