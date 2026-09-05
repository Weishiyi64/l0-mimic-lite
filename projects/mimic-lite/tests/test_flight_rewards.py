import unittest

import torch

import active_adaptation as aa

aa.set_backend("mjlab")

from mimic_lite.tasks.progressive_l0 import (
    _contains_consecutive_true,
    _set_group_probability_mass,
)
from mimic_lite.tasks.rewards.feet import (
    _flight_tracking_reward,
    _reference_flight_phase_masks,
)


class TestFlightRewardHelpers(unittest.TestCase):
    def test_phase_mask_requires_sustained_future_flight(self):
        contacts = torch.tensor(
            [
                [[1, 1], [1, 1], [0, 0], [0, 0], [0, 0]],
                [[1, 1], [1, 1], [0, 0], [1, 1], [0, 0]],
                [[1, 1], [0, 0], [0, 0], [0, 0], [0, 0]],
            ],
            dtype=torch.bool,
        )
        flight, preflight = _reference_flight_phase_masks(contacts, 1, 3)
        torch.testing.assert_close(
            flight, torch.tensor([False, False, True])
        )
        torch.testing.assert_close(
            preflight, torch.tensor([True, False, False])
        )

    def test_flight_tracking_reward_is_bounded(self):
        reward = _flight_tracking_reward(torch.tensor([0.0, 0.06]), 0.06)
        torch.testing.assert_close(reward[0], torch.tensor([1.0]))
        expected = torch.exp(torch.tensor(-1.0)).reshape(1)
        torch.testing.assert_close(reward[1], expected)
        self.assertTrue(torch.all((reward >= 0.0) & (reward <= 1.0)))


class TestFlightTargetedSampling(unittest.TestCase):
    def test_consecutive_flight_gate_filters_short_labels(self):
        self.assertTrue(
            _contains_consecutive_true(
                torch.tensor([False, True, True, True, True, True]), 5
            )
        )
        self.assertFalse(
            _contains_consecutive_true(
                torch.tensor([True, True, False, True, True, True]), 4
            )
        )

    def test_target_group_keeps_requested_probability_mass(self):
        probabilities = torch.tensor([0.1, 0.2, 0.3, 0.4])
        flight = torch.tensor([True, False, True, False])
        result = _set_group_probability_mass(
            probabilities, flight, 0.15 / 0.70
        )
        torch.testing.assert_close(result.sum(), torch.tensor(1.0))
        torch.testing.assert_close(
            result[flight].sum(), torch.tensor(0.15 / 0.70)
        )


if __name__ == "__main__":
    unittest.main()
