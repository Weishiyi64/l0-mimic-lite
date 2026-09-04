from __future__ import annotations

import unittest

import torch

import active_adaptation as aa

aa.set_backend("mjlab")

from mimic_lite.tasks.terminations import _phase_aware_root_z_gate


class PhaseAwareRootZGateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.was_flight = torch.tensor([False, False, True, True])
        self.grace = torch.zeros(4, dtype=torch.int32)

    def test_support_is_strict_and_reference_flight_is_relaxed(self) -> None:
        exceeded, min_steps, flight, next_grace = _phase_aware_root_z_gate(
            torch.tensor([0.09, 0.09, 0.11, 0.13]),
            torch.tensor([[True, True], [False, True], [False, False], [False, False]]),
            self.was_flight,
            self.grace,
            support_threshold=0.08,
            flight_threshold=0.12,
            support_min_steps=10,
            flight_min_steps=15,
            landing_grace_steps=5,
        )

        self.assertEqual(exceeded.tolist(), [True, True, False, True])
        self.assertEqual(min_steps.tolist(), [10, 10, 15, 15])
        self.assertEqual(flight.tolist(), [False, False, True, True])
        self.assertEqual(next_grace.tolist(), [0, 0, 0, 0])

    def test_touchdown_starts_grace_and_grace_counts_down(self) -> None:
        exceeded, _, flight, next_grace = _phase_aware_root_z_gate(
            torch.full((4,), 0.20),
            torch.tensor([[True, False], [True, True], [True, False], [True, True]]),
            self.was_flight,
            self.grace,
            support_threshold=0.08,
            flight_threshold=0.12,
            support_min_steps=10,
            flight_min_steps=15,
            landing_grace_steps=5,
        )

        self.assertEqual(flight.tolist(), [False, False, False, False])
        self.assertEqual(exceeded.tolist(), [True, True, False, False])
        self.assertEqual(next_grace.tolist(), [0, 0, 4, 4])

        exceeded, _, _, next_grace = _phase_aware_root_z_gate(
            torch.full((4,), 0.20),
            torch.tensor([[True, True]] * 4),
            flight,
            next_grace,
            support_threshold=0.08,
            flight_threshold=0.12,
            support_min_steps=10,
            flight_min_steps=15,
            landing_grace_steps=5,
        )
        self.assertEqual(exceeded.tolist(), [True, True, False, False])
        self.assertEqual(next_grace.tolist(), [0, 0, 3, 3])

    def test_rejects_malformed_contact_mask(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            _phase_aware_root_z_gate(
                torch.tensor([0.1]),
                torch.tensor([[False, False, False]]),
                torch.tensor([False]),
                torch.zeros(1, dtype=torch.int32),
                support_threshold=0.08,
                flight_threshold=0.12,
                support_min_steps=10,
                flight_min_steps=15,
                landing_grace_steps=5,
            )


if __name__ == "__main__":
    unittest.main()
