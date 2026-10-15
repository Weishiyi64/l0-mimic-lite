from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from tensordict import TensorDict
from active_adaptation.helpers import prepare_policy_checkpoint

MIMIC_LITE_ROOT = Path(__file__).resolve().parents[1]
if str(MIMIC_LITE_ROOT) not in sys.path:
    sys.path.insert(0, str(MIMIC_LITE_ROOT))

from mimic_lite_learning.ppo import PPOConfig, PPOPolicy


class PaceStarTrainingTests(unittest.TestCase):
    """Regression checks for PACE/STAR batching semantics."""

    @staticmethod
    def _policy(**cfg_overrides) -> PPOPolicy:
        cfg = {
            "pace_metadata_key": "_pace_star",
            "pace_enabled": True,
            "star_enabled": True,
            "star_start_update": 0,
            "star_topk_ratio": 0.05,
            "star_resample_ratio": 0.25,
            "num_minibatches": 2,
        }
        cfg.update(cfg_overrides)
        policy = PPOPolicy.__new__(PPOPolicy)
        object.__setattr__(policy, "cfg", SimpleNamespace(**cfg))
        object.__setattr__(policy, "device", torch.device("cpu"))
        return policy

    def test_star_can_start_after_a_pace_only_stabilization_window(self):
        policy = self._policy(star_start_update=50)
        object.__setattr__(policy, "num_updates", 49)
        self.assertFalse(policy._star_active())

        object.__setattr__(policy, "num_updates", 50)
        self.assertTrue(policy._star_active())

    def test_checkpoint_transfer_drops_training_state(self):
        policy_state = {
            "actor": {"weight": torch.ones(1)},
            "critic": {"weight": torch.ones(1)},
            "last_iter": 10000,
            "optimizer_state": {"lr_policy": 1.0e-4},
            "pace_state": {"consolidation_weight": 0.9},
        }

        transferred = prepare_policy_checkpoint(
            {"policy": policy_state}, "transfer"
        )

        self.assertEqual(set(transferred), {"actor", "critic"})
        self.assertIn("optimizer_state", policy_state)

    def test_checkpoint_resume_keeps_training_state(self):
        policy_state = {
            "actor": {},
            "last_iter": 200,
            "optimizer_state": {"lr_policy": 1.0e-5},
            "pace_state": {"consolidation_weight": 0.3},
        }

        resumed = prepare_policy_checkpoint({"policy": policy_state}, "resume")

        self.assertIs(resumed, policy_state)

    def test_checkpoint_without_policy_fails_immediately(self):
        with self.assertRaisesRegex(KeyError, "policy"):
            prepare_policy_checkpoint({}, "transfer")

    def test_star_pool_keeps_only_the_selected_bin_fragment_pair(self):
        policy = self._policy(num_minibatches=1)
        metadata = torch.tensor(
            [[
                [1.0, 2.0, 10.0],
                [1.0, 2.0, 10.0],
                [1.0, 0.5, 11.0],
                [1.0, 0.5, 11.0],
            ]]
        )
        rollout = TensorDict(
            {
                "_pace_star": metadata,
                "is_init": torch.zeros(1, 4, 1, dtype=torch.bool),
                "star_raw_advantage": torch.tensor(
                    [[[4.0], [2.0], [100.0], [100.0]]]
                ),
            },
            batch_size=[1, 4],
        )

        star_pool = policy._build_star_pool(rollout)

        self.assertIsNotNone(star_pool)
        assert star_pool is not None
        indices, weights, metrics = star_pool
        self.assertEqual(indices.tolist(), [0, 1])
        self.assertTrue(torch.allclose(weights, torch.tensor([0.5, 0.5])))
        self.assertEqual(metrics["star/selected_pairs"], 1.0)
        self.assertEqual(metrics["star/selected_fragments"], 1.0)

    def test_pace_batches_exclude_init_slots_before_star_ratio(self):
        policy = self._policy()
        roles = torch.zeros(10, 4, 3)
        roles[:5, :, 0] = 1.0
        is_init = torch.zeros(10, 4, 1, dtype=torch.bool)
        is_init[0] = True
        sample_ids = torch.arange(40).reshape(10, 4, 1)
        rollout = TensorDict(
            {
                "_pace_star": roles,
                "is_init": is_init,
                "sample_id": sample_ids,
            },
            batch_size=[10, 4],
        )
        star_indices = torch.tensor([4, 5], dtype=torch.long)
        star_weights = torch.tensor([0.5, 0.5])
        star_pool = (star_indices, star_weights, {})

        batches = list(policy._make_training_batches(rollout, star_pool))

        self.assertEqual(len(batches), 2)
        for batch in batches:
            valid = ~batch["is_init"].squeeze(-1)
            acquisition = batch["_pace_star"][..., 0] > 0.5
            self.assertTrue(torch.all(valid))
            self.assertEqual(int(acquisition.sum().item()), 8)
            self.assertEqual(int((~acquisition).sum().item()), 10)

    def test_stage2_config_supports_split_policy_and_critic_rates(self):
        cfg = PPOConfig(policy_lr=1.0e-5, critic_lr=3.0e-4)

        self.assertEqual(cfg.policy_lr, 1.0e-5)
        self.assertEqual(cfg.critic_lr, 3.0e-4)

    def test_kl_stop_triggers_after_rollout_rate_adaptation(self):
        policy = self._policy(
            adaptive_lr_min=1.0e-7,
            adaptive_lr_max=3.0e-5,
            kl_early_stop_multiplier=2.0,
        )
        object.__setattr__(policy, "desired_kl", 0.01)
        object.__setattr__(policy, "lr_policy", 1.0e-5)
        parameter = torch.nn.Parameter(torch.zeros(()))
        optimizer = torch.optim.Adam([parameter], lr=policy.lr_policy)
        object.__setattr__(policy, "opt_policy", optimizer)

        mean_kl = policy._global_mean_kl(torch.tensor(0.03))
        policy._adapt_policy_lr(mean_kl)

        self.assertAlmostEqual(mean_kl, 0.03, places=6)
        self.assertAlmostEqual(policy.lr_policy, 1.0e-5 / 1.2)
        self.assertAlmostEqual(
            optimizer.param_groups[0]["lr"], policy.lr_policy
        )
        self.assertTrue(policy._should_early_stop_kl(mean_kl))

    def test_kl_stop_can_be_disabled_for_historical_configs(self):
        policy = self._policy(kl_early_stop_multiplier=None)
        object.__setattr__(policy, "desired_kl", 0.01)

        self.assertFalse(policy._should_early_stop_kl(1.0))

    def test_conservative_continuation_kl_band_and_lr_bounds(self):
        policy = self._policy(
            adaptive_lr_min=1.0e-6,
            adaptive_lr_max=1.0e-5,
            kl_early_stop_multiplier=2.0,
        )
        object.__setattr__(policy, "desired_kl", 1.5e-3)
        object.__setattr__(policy, "lr_policy", 5.0e-6)
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=policy.lr_policy)
        object.__setattr__(policy, "opt_policy", optimizer)
        for kl in (7.5e-4, 1.5e-3, 3.0e-3):
            policy._adapt_policy_lr(kl)
            self.assertEqual(policy.lr_policy, 5.0e-6)
            self.assertFalse(policy._should_early_stop_kl(kl))
        for _ in range(20):
            policy._adapt_policy_lr(5.0e-4)
        self.assertEqual(policy.lr_policy, 1.0e-5)
        for _ in range(20):
            policy._adapt_policy_lr(4.0e-3)
        self.assertEqual(policy.lr_policy, 1.0e-6)
        self.assertEqual(optimizer.param_groups[0]["lr"], 1.0e-6)
        self.assertTrue(policy._should_early_stop_kl(4.0e-3))

    def test_rollout_max_kl_dominates_low_opening_minibatch(self):
        policy = self._policy(
            adaptive_lr_min=1.0e-7,
            adaptive_lr_max=3.0e-5,
        )
        object.__setattr__(policy, "desired_kl", 0.01)
        object.__setattr__(policy, "lr_policy", 1.0e-5)
        parameter = torch.nn.Parameter(torch.zeros(()))
        optimizer = torch.optim.Adam([parameter], lr=policy.lr_policy)
        object.__setattr__(policy, "opt_policy", optimizer)

        minibatch_kls = [0.001, 0.03]
        policy._adapt_policy_lr(max(minibatch_kls))

        self.assertAlmostEqual(policy.lr_policy, 1.0e-5 / 1.2)
        self.assertAlmostEqual(
            optimizer.param_groups[0]["lr"], policy.lr_policy
        )

    @staticmethod
    def _checkpoint_policy() -> PPOPolicy:
        policy = PPOPolicy.__new__(PPOPolicy)
        torch.nn.Module.__init__(policy)
        object.__setattr__(
            policy,
            "cfg",
            SimpleNamespace(
                pace_enabled=False,
                pace_reference_acquisition_ratio=0.6,
                pace_consolidation_base=0.3,
            ),
        )
        object.__setattr__(policy, "env", SimpleNamespace(current_iter=7))
        policy.actor = torch.nn.Linear(2, 2)
        policy.critic = torch.nn.Linear(2, 1)
        object.__setattr__(
            policy,
            "opt_policy",
            torch.optim.Adam(policy.actor.parameters(), lr=1.0e-5),
        )
        object.__setattr__(
            policy,
            "opt_critic",
            torch.optim.Adam(policy.critic.parameters(), lr=3.0e-4),
        )
        object.__setattr__(policy, "lr_policy", 1.0e-5)
        object.__setattr__(policy, "lr_critic", 3.0e-4)
        object.__setattr__(policy, "num_updates", 11)
        object.__setattr__(policy, "pace_acquisition_ratio_ema", 0.6)
        object.__setattr__(policy, "pace_consolidation_weight", 0.3)
        return policy

    def test_checkpoint_round_trip_restores_optimizer_rates_and_progress(self):
        source = self._checkpoint_policy()
        checkpoint = source.state_dict()
        restored = self._checkpoint_policy()
        object.__setattr__(restored, "lr_policy", 9.0e-6)
        object.__setattr__(restored, "lr_critic", 9.0e-5)
        object.__setattr__(restored, "num_updates", 0)

        failed_keys = restored.load_state_dict(checkpoint)

        self.assertEqual(failed_keys, [])
        self.assertEqual(restored.lr_policy, 1.0e-5)
        self.assertEqual(restored.lr_critic, 3.0e-4)
        self.assertEqual(restored.num_updates, 11)
        self.assertEqual(restored.opt_policy.param_groups[0]["lr"], 1.0e-5)
        self.assertEqual(restored.opt_critic.param_groups[0]["lr"], 3.0e-4)


if __name__ == "__main__":
    unittest.main()
