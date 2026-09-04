from __future__ import annotations

import importlib.util
import sys
import unittest
import xml.etree.ElementTree as ET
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
    def test_identity_quat_uses_lowest_capsule_surface(self):
        pos = torch.tensor([[[0.0, 0.0, 0.034], [0.0, 0.0, 0.12]]])
        quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]])
        segments = foot_endpoints.l0_foot_capsule_segments("cpu", torch.float32)
        per_geom, height = foot_endpoints.foot_capsule_surface_heights_w(
            pos,
            quat,
            segments,
            foot_endpoints.L0_FOOT_CAPSULE_RADIUS,
        )

        torch.testing.assert_close(per_geom[0, 0], torch.zeros(4))
        self.assertAlmostEqual(float(height[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(height[0, 1]), 0.12 - 0.034, places=5)

    def test_pitch_uses_lowest_segment_endpoint_not_midpoint(self):
        pos = torch.tensor([[[0.0, 0.0, 0.1]]])
        half_sqrt_two = 2.0**-0.5
        quat = torch.tensor(
            [[[half_sqrt_two, 0.0, half_sqrt_two, 0.0]]]
        )
        segments = foot_endpoints.l0_foot_capsule_segments("cpu", torch.float32)

        per_geom, height = foot_endpoints.foot_capsule_surface_heights_w(
            pos,
            quat,
            segments,
            foot_endpoints.L0_FOOT_CAPSULE_RADIUS,
        )

        expected = torch.tensor([[[0.032, 0.032, 0.147, 0.147]]])
        torch.testing.assert_close(per_geom, expected, atol=1e-6, rtol=0.0)
        self.assertAlmostEqual(float(height[0, 0]), 0.032, places=5)

    def test_capsule_geometry_matches_training_and_sim2sim_mjcf(self):
        expected_segments = foot_endpoints.l0_foot_capsule_segments(
            "cpu",
            torch.float64,
        )
        xml_dir = MIMIC / "mimic_lite" / "assets" / "l0_v2" / "xmls"

        for filename in ("l0_v2.xml", "l0_v2_sim2sim.xml"):
            with self.subTest(filename=filename):
                root = ET.parse(xml_dir / filename).getroot()
                capsule_default = root.find(
                    ".//default[@class='foot_capsule']/geom"
                )
                self.assertIsNotNone(capsule_default)
                radius = float(capsule_default.attrib["size"].split()[0])

                ankle = root.find(".//body[@name='left_ankle_roll_link']")
                self.assertIsNotNone(ankle)
                geoms = sorted(
                    (
                        geom
                        for geom in ankle.findall("geom")
                        if geom.attrib.get("name", "").startswith(
                            "left_foot"
                        )
                    ),
                    key=lambda geom: geom.attrib["name"],
                )
                self.assertEqual(len(geoms), 4)
                actual_segments = torch.tensor(
                    [
                        [float(value) for value in geom.attrib["fromto"].split()]
                        for geom in geoms
                    ],
                    dtype=torch.float64,
                ).reshape(4, 2, 3)

                torch.testing.assert_close(actual_segments, expected_segments)
                self.assertAlmostEqual(
                    radius,
                    foot_endpoints.L0_FOOT_CAPSULE_RADIUS,
                )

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
