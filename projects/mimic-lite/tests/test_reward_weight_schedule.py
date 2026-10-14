from __future__ import annotations

import unittest
from collections import OrderedDict
from types import SimpleNamespace

import active_adaptation as aa

if not aa._BACKEND_SET:
    aa.set_backend("mjlab")

from active_adaptation.envs.env_base import _EnvBase


class RewardWeightScheduleTests(unittest.TestCase):
    @staticmethod
    def _env(schedule):
        env = _EnvBase.__new__(_EnvBase)
        reward = SimpleNamespace(weight=9.0)
        group = SimpleNamespace(funcs=OrderedDict(target=reward))
        env.reward_groups = OrderedDict(loco=group)
        env.extra = {}
        env.current_iter = 0
        env._reward_weight_schedules = env._parse_reward_weight_schedules(schedule)
        return env, reward

    def test_piecewise_linear_schedule_changes_live_reward_weight(self):
        env, reward = self._env(
            [
                {
                    "group": "loco",
                    "term": "target",
                    "points": [[0, 0.0], [500, 1.0], [1500, 3.0]],
                }
            ]
        )

        expected = {0: 0.0, 250: 0.5, 500: 1.0, 1000: 2.0, 2000: 3.0}
        for update, weight in expected.items():
            env.set_progress(update)
            self.assertAlmostEqual(reward.weight, weight)
            self.assertAlmostEqual(
                env.extra["reward_schedule/loco/target_weight"], weight
            )

    def test_unknown_reward_term_fails_fast(self):
        with self.assertRaisesRegex(ValueError, "unknown reward term"):
            self._env(
                [
                    {
                        "group": "loco",
                        "term": "missing",
                        "points": [[0, 0.0], [1, 1.0]],
                    }
                ]
            )

    def test_duplicate_and_non_monotonic_schedules_fail_fast(self):
        duplicate = [
            {"group": "loco", "term": "target", "points": [[0, 0], [1, 1]]},
            {"group": "loco", "term": "target", "points": [[0, 1], [2, 2]]},
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self._env(duplicate)

        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            self._env(
                [
                    {
                        "group": "loco",
                        "term": "target",
                        "points": [[0, 0.0], [0, 1.0]],
                    }
                ]
            )


if __name__ == "__main__":
    unittest.main()
