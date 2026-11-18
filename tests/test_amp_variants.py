"""CPU regressions for the retained L0 recipe and AMP implementations; no logs or archives required."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import src.tasks  # Registers the tasks from this checkout.
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from rsl_rl.algorithms.amp_ppo import AMPPPO
from rsl_rl.modules import ActorCritic, EmpiricalNormalization
from rsl_rl.modules.discriminator import AMPDiscriminator, _DiscNormalizer
from rsl_rl.runners.amp_variants import amp_training_semantics
from src.tasks.amp_loco.amp_env import (
    AmpManagerBasedRlEnv,
    CorrectedManagerBasedRlEnv,
    amp_env_class,
)
from src.tasks.amp_loco.mdp import legacy_rewards, rewards
from src.tasks.amp_loco.mdp.refinement import STATIONARY_POSE_DELAY_S
from src.tasks.amp_loco.rl.runner import AMPOnPolicyRunner


class AmpVariantsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_single_flat_recipe(self):
        self.assertEqual({t for t in list_tasks() if "flat" in t.lower() and ("l0" in t.lower())}, {"l0_flat_amp"})
        agent, env = load_rl_cfg("l0_flat_amp"), load_env_cfg("l0_flat_amp")
        self.assertEqual(agent.amp_training_variant, "c2")
        self.assertEqual(agent.seed, 42)
        self.assertEqual(env.scene.num_envs, 4096)
        self.assertEqual(agent.amp_num_preload_transitions, 2_000_000)
        motion_sources = (
            (agent.amp_motion_files,) if isinstance(agent.amp_motion_files, str)
            else agent.amp_motion_files
        )
        motion_files = [p for source in motion_sources for p in Path(source).glob("*.txt")]
        self.assertEqual(len(motion_files), 26)
        total_weight = sum(json.loads(p.read_text())["MotionWeight"] for p in motion_files)
        turn_stop_weight = sum(
            json.loads(p.read_text())["MotionWeight"]
            for p in motion_files if p.parent.name == "amp_turn_stop_policy6200_v2"
        )
        self.assertAlmostEqual(turn_stop_weight / total_weight, 0.1)
        self.assertTrue(agent.amp_mirror_invariant)
        self.assertEqual(agent.actor.hidden_dims, (784,392,196))
        self.assertIs(amp_env_class(env, agent), CorrectedManagerBasedRlEnv)
        self.assertIs(env.rewards["torque_l2_1"].func, rewards.torque_l2)

    def test_cli_defaults(self):
        import mjlab
        import tyro
        from scripts.train import TrainConfig
        parsed = tyro.cli(TrainConfig, default=TrainConfig.from_task("l0_flat_amp"), config=mjlab.TYRO_FLAGS, args=[])
        self.assertTrue(parsed.agent.amp_mirror_invariant)
        self.assertEqual(parsed.env.events["foot_friction"].params["ranges"][0], (.2,1.2))
        self.assertIn("pair_physics", parsed.env.events)
        self.assertIn("pair_motors", parsed.env.events)
        self.assertEqual(STATIONARY_POSE_DELAY_S, 0.5)
        self.assertEqual(
            parsed.env.rewards["stationary_reference_pose"].params["activation_delay_s"],
            0.5,
        )
        self.assertIsNone(parsed.stationary_pose_delay_s)
        self.assertEqual(parsed.stationary_reward_recipe, "reference")
        self.assertEqual(parsed.amp_data_recipe, "configured")

    def test_stationary_pose_delay_override_is_isolated_and_validated(self):
        from scripts.train import configure_stationary_pose_delay
        env = load_env_cfg("l0_flat_amp")
        original = set(env.rewards)
        configure_stationary_pose_delay(env, 0.2)
        self.assertEqual(set(env.rewards), original)
        self.assertEqual(
            env.rewards["stationary_reference_pose"].params["activation_delay_s"], 0.2,
        )
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            configure_stationary_pose_delay(env, -0.1)

    def test_legacy_four_reward_recipe_matches_archived_run(self):
        from src.tasks.amp_loco.config.l0.env_cfgs import l0_amp_flat_env_cfg
        from src.tasks.amp_loco.mdp.legacy_stationary import configure_legacy_stationary_rewards

        env = l0_amp_flat_env_cfg()
        configure_legacy_stationary_rewards(env)
        assert "stationary_reference_pose" not in env.rewards
        assert env.rewards["stationary_joint_velocity"].weight == -0.05
        assert env.rewards["stationary_base_velocity"].weight == -1.0
        assert env.rewards["stationary_foot_fore_aft_distance"].weight == -10.0
        assert env.rewards["stationary_foot_yaw_alignment"].weight == -10.0
        assert env.rewards["stationary_joint_velocity"].params["activation_delay_s"] == 1.0
        assert env.rewards["stationary_base_velocity"].params["activation_delay_s"] == 1.0

    def test_legacy_rewards_keep_index_and_history_behavior(self):
        # Distinct actuator and DoF ordering makes the historical indexing visible.
        data = SimpleNamespace(
            actuator_force=torch.tensor([[1., 2., 3., 4.]]),
            indexing=SimpleNamespace(joint_v_adr=torch.tensor([2, 0, 3, 1])),
            data=SimpleNamespace(qfrc_actuator=torch.tensor([[1., 2., 3., 4.]])),
        )
        history = torch.zeros(1, 2, 3, 3)
        history[0, 0, :, 0] = 2.  # One slot in contact for three history samples.
        env = SimpleNamespace(scene={
            "robot": SimpleNamespace(data=data),
            "contact": SimpleNamespace(data=SimpleNamespace(force_history=history)),
        })
        cfg = SimpleNamespace(name="robot", joint_ids=[0])
        self.assertEqual(legacy_rewards.torque_l2(env, cfg).item(), 1.)
        self.assertEqual(rewards.torque_l2(env, cfg).item(), 9.)
        self.assertEqual(legacy_rewards.contact_collision_cost(env, "contact").item(), 3.)
        self.assertEqual(rewards.contact_collision_cost(env, "contact").item(), 1.)

    def test_legacy_normalizer_exact_arithmetic_and_cutoff(self):
        torch.manual_seed(13)
        normalizer = _DiscNormalizer(3, until=10)
        mean, var, count = torch.zeros(3), torch.ones(3), torch.zeros(1)
        for n in (7, 5, 8):
            x = torch.randn(n, 3)
            if count.item() < 10:
                new_count = count + n
                delta = x.mean(0) - mean
                mean = mean + delta * (n / new_count)
                var = (var * count + x.var(0, unbiased=False) * n + delta ** 2 * count * n / new_count) / new_count
                count = new_count
            normalizer.update_legacy(x)
            for actual, expected in ((normalizer._mean, mean), (normalizer._var, var), (normalizer.count, count)):
                self.assertTrue(torch.equal(actual, expected))

    def test_amp_updates_count_and_freeze_the_right_samples(self):
        for legacy in (True, False):
            with self.subTest(legacy=legacy), contextlib.redirect_stdout(io.StringIO()):
                torch.manual_seed(42)
                policy = ActorCritic(45, 50, 12, actor_hidden_dims=[16], critic_hidden_dims=[16])
                disc = AMPDiscriminator(3, 2, 0.01, [16], "cpu")
                alg = AMPPPO(policy, disc, num_learning_epochs=3, num_mini_batches=2,
                             amp_policy_minibatch_normalization=legacy)
                alg.init_storage("rl", 8, 3, [45], [50], [12])
                policy_frames, expert_frames = [], []
                with torch.no_grad():
                    for _ in range(3):
                        alg.act(torch.randn(8, 45), torch.randn(8, 50))
                        p, e = torch.randn(8, 6), torch.randn(8, 6) + 4
                        policy_frames.append(p)
                        expert_frames.append(e)
                        alg.process_env_step(torch.rand(8), torch.zeros(8), {}, p, e)
                    alg.compute_returns(torch.randn(8, 50))
                seen_counts = []
                hook = disc.disc_obs_normalizer.register_forward_pre_hook(
                    lambda mod, args: seen_counts.append(mod.count.item()))
                loss = alg.update()
                hook.remove()
                self.assertTrue(all(torch.isfinite(torch.as_tensor(v)).all() for v in loss.values()))
                self.assertEqual(disc.disc_obs_normalizer.count.item(), 8 * 3 * 2 * (3 if legacy else 2))
                if legacy:
                    self.assertGreater(max(seen_counts), 0)
                else:
                    self.assertEqual(set(seen_counts), {0})
                    frames = torch.cat(policy_frames + expert_frames).reshape(-1, 3)
                    torch.testing.assert_close(disc.disc_obs_normalizer._mean, frames.mean(0))
                    torch.testing.assert_close(disc.disc_obs_normalizer._var, frames.var(0, unbiased=False))

    def test_export_mode_side_effect_is_only_in_original(self):
        for variant in ("original", "c2", "c2_amp_fixed"):
            with self.subTest(variant=variant), contextlib.redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as tmp:
                runner = AMPOnPolicyRunner.__new__(AMPOnPolicyRunner)
                policy = ActorCritic(45, 50, 12, actor_hidden_dims=[16], critic_hidden_dims=[16])
                runner.alg = SimpleNamespace(policy=policy)
                runner.empirical_normalization = True
                runner.obs_normalizer = EmpiricalNormalization(45)
                runner.privileged_obs_normalizer = EmpiricalNormalization(50)
                runner.amp_semantics = amp_training_semantics(variant)
                before = {k: v.clone() for k, v in policy.state_dict().items()}
                # Execute the exported wrapper, without invoking the ONNX compiler.
                with patch("torch.onnx.export", side_effect=lambda model, sample, *a, **kw: model(sample)):
                    runner._export_policy_to_onnx(tmp)
                self.assertEqual(policy.training, variant != "original")
                self.assertEqual(runner.obs_normalizer.training, variant != "original")
                self.assertTrue(runner.privileged_obs_normalizer.training)
                self.assertEqual(runner.obs_normalizer.count.item(), 0)
                self.assertTrue(all(torch.equal(v, before[k]) for k, v in policy.state_dict().items()))

if __name__ == "__main__":
    unittest.main()
