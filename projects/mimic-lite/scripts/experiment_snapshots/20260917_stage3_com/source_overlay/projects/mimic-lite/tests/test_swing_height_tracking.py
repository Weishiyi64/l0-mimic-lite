"""Exercise production reward computation with controlled measured geometry."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
import active_adaptation as aa
aa.set_backend('mjlab')
from mimic_lite.tasks.rewards import swing_height_tracking as module
from mimic_lite.tasks.rewards.feet import swing_foot_height_exp


class HeightTrackingTests(unittest.TestCase):
    def compute(self, actual, reference=None, contact=None, legacy=False):
        actual = torch.tensor(actual, dtype=torch.float32)
        reference = torch.full_like(actual, 0.05) if reference is None else torch.tensor(reference)
        contact = torch.zeros_like(actual, dtype=torch.bool) if contact is None else torch.tensor(contact)
        fixture = SimpleNamespace(
            body_indices_tracking=[0, 1], body_names=['left', 'right'],
            env=SimpleNamespace(scene=SimpleNamespace(env_origins=torch.zeros(len(actual), 3))),
            command_manager=SimpleNamespace(ref_body_lin_vel_w=torch.zeros(len(actual), 2, 3)),
            use_sole_endpoints=True, capsule_segments=None,
            reference_contact_height=0.015, reference_contact_speed=0.25,
            min_reference_height=0.02, tolerance=0.005, sigma=0.06,
            clearance_margin=0.01 if legacy else 0.0,
        )
        target = 'mimic_lite.tasks.rewards.feet' if legacy else module.__name__
        cls = swing_foot_height_exp if legacy else module.swing_foot_height_tracking_exp
        with patch(target + '._foot_clearance_heights', return_value=(reference, actual)), \
             patch(target + '._reference_foot_contact_mask', return_value=contact):
            return cls._compute(fixture)

    def test_overlift_no_longer_gets_full_reward(self):
        points = [[0.055, 0.055], [0.10, 0.10], [0.15, 0.15]]
        old, _ = self.compute(points, legacy=True)
        new, mask = self.compute(points)
        torch.testing.assert_close(old, torch.ones_like(old))
        self.assertGreater(new[0].item(), new[1].item())
        self.assertGreater(new[1].item(), new[2].item())
        self.assertTrue(mask.all())

    def test_equal_underlift_overlift_and_tolerance(self):
        r, _ = self.compute([[0.03, 0.03], [0.07, 0.07], [0.05, 0.05], [0.046, 0.054]])
        torch.testing.assert_close(r[0], r[1])
        torch.testing.assert_close(r[2:], torch.ones_like(r[2:]))

    def test_contact_and_near_ground_feet_inactive(self):
        r, mask = self.compute([[0.05, 0.5], [0.5, 0.5], [0.5, 0.5]],
                              reference=[[0.05, 0.0], [0.05, 0.05], [0.019, 0.019]],
                              contact=[[False, True], [True, True], [False, False]])
        torch.testing.assert_close(r, torch.tensor([[1.0], [0.0], [0.0]]))
        self.assertEqual(mask.tolist(), [[True], [False], [False]])

    def test_mirror_invariance_and_flight_normalization(self):
        r, _ = self.compute([[0.08, 0.0], [0.0, 0.08], [0.08, 0.08]],
                              reference=[[0.05, 0.0], [0.0, 0.05], [0.05, 0.05]],
                              contact=[[False, True], [True, False], [False, False]])
        torch.testing.assert_close(r, r[0].expand_as(r))
        self.assertTrue(torch.isfinite(r).all() and ((r >= 0) & (r <= 1)).all())


if __name__ == '__main__':
    unittest.main()
