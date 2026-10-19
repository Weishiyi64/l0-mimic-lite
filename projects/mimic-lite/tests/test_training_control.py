"""CPU decision, coverage, first-episode, and checkpoint regressions; no simulator."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from omegaconf import OmegaConf
import active_adaptation as aa

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
if not aa._BACKEND_SET:
    aa.set_backend("mjlab")

from mimic_lite_learning.training_control import (
    ERROR_KEYS, ENDPOINT_KEYS, MotionCase, ValidationDecisions, enabled, last_reward_change,
    motion_panel, panel_fingerprint, uses_random_upper, validate_options,
)
from mimic_lite_learning.selection_metrics import FirstEpisodeMetrics, PhysicalMetricCapture
from mimic_lite_learning.training_control_runtime import TrainingControl, finite_policy, restore_environment


def options(**changes):
    result = OmegaConf.to_container(OmegaConf.load(PROJECT / "cfg/train.yaml").training_control)
    result.update(changes)
    return result


def report(scale=1.0):
    row = {key: scale * value for key, value in zip(ERROR_KEYS, (.01, .04, .06, .04))}
    row.update({key: .03 for key in ENDPOINT_KEYS})
    row.update(completion_rate=1.0, abnormal_termination_rate=0.0, progress=1.0)
    return {"clips": {"walk/one.npz": deepcopy(row), "bow/two.npz": deepcopy(row)}}


class PhysicalMetricCaptureTests(unittest.TestCase):
    def test_head_fk_receives_active_asset_kinematics(self):
        capture = PhysicalMetricCapture.__new__(PhysicalMetricCapture)
        capture.upper_body_kinematics = object()
        identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        capture.head_pose = Mock(
            return_value=(torch.zeros(1, 3), identity.clone())
        )
        capture.hands = SimpleNamespace(
            _target_endpoint_pose=Mock(
                return_value=(torch.zeros(1, 2, 3), identity[:, None].expand(1, 2, 4))
            ),
            _robot_endpoint_pose=Mock(
                return_value=(torch.zeros(1, 2, 3), identity[:, None].expand(1, 2, 4))
            ),
        )
        capture.neck_indices = [0, 1, 2]
        capture.head_index = 0
        capture.root_index = 0
        capture.command = SimpleNamespace(
            reward_current_step_index=0,
            ref_root_pos_future_w=torch.zeros(1, 1, 3),
            ref_root_quat_future_w=identity[:, None],
            ref_joint_pos=torch.zeros(1, 3),
            asset=SimpleNamespace(
                data=SimpleNamespace(body_link_quat_w=identity[:, None])
            ),
            body_pos_error_local=torch.zeros(1, 1),
            joint_pos_error=torch.zeros(1, 3),
            body_ori_error_local=torch.zeros(1, 1),
            body_pos_error=torch.zeros(1, 1),
        )
        capture.env = SimpleNamespace(reward_groups={})

        capture()

        self.assertIs(
            capture.head_pose.call_args.args[3], capture.upper_body_kinematics
        )


class DecisionTests(unittest.TestCase):
    def test_missing_and_default_configuration_disable_both_features(self):
        self.assertFalse(enabled({}))
        self.assertFalse(enabled({"training_control": options()}))
        self.assertTrue(enabled({"training_control": options(select_best=True)}))
        self.assertTrue(enabled({"training_control": options(early_stop=True)}))

    def test_score_is_baseline_normalized_and_equal_per_motion(self):
        decisions = ValidationDecisions(options(), report())
        self.assertEqual(decisions.scores(report()), {"walk/one.npz": 1.0, "bow/two.npz": 1.0})
        self.assertAlmostEqual(decisions.update(report(.5), 1, False)["score"], .5)

    def test_a_failing_motion_is_not_hidden_by_the_mean(self):
        decisions = ValidationDecisions(options(), report())
        decisions.update(report(), 0, False)
        failure = report(.1)
        failure["clips"]["bow/two.npz"].update(completion_rate=.97, abnormal_termination_rate=.03)
        result = decisions.update(failure, 100, True)
        self.assertFalse(result["valid"])
        self.assertFalse(result["improved"])
        self.assertEqual(decisions.best_iteration, 0)

    def test_best_updates_before_early_stop_eligibility(self):
        decisions = ValidationDecisions(options(early_stop=True), report())
        decisions.update(report(), 0, False)
        result = decisions.update(report(.8), 100, False)
        self.assertTrue(result["improved"])
        self.assertEqual(decisions.best_iteration, 100)
        self.assertEqual(decisions.stagnant_evals, 0)
        self.assertIsNone(result["reason"])

    def test_target_requires_streak_and_stagnation(self):
        decisions = ValidationDecisions(options(early_stop=True), report())
        decisions.update(report(), 0, False)
        for iteration in (100, 200):
            self.assertIsNone(decisions.update(report(), iteration, True)["reason"])
        self.assertEqual(decisions.update(report(), 300, True)["reason"], "target_met")

    def test_target_stop_can_be_disabled_without_disabling_plateau(self):
        decisions = ValidationDecisions(options(early_stop=True, stop_on_target=False), report())
        decisions.update(report(), 0, False)
        for iteration in range(1, 5):
            result = decisions.update(report(), iteration, True)
            self.assertTrue(result["target_met"])
            self.assertIsNone(result["reason"])
        self.assertEqual(decisions.update(report(), 5, True)["reason"], "plateau")

    def test_missing_target_switch_preserves_historical_behavior(self):
        old = options(early_stop=True)
        old.pop("stop_on_target")
        decisions = ValidationDecisions(old, report())
        decisions.update(report(), 0, False)
        for iteration in range(1, 4):
            result = decisions.update(report(), iteration, True)
        self.assertEqual(result["reason"], "target_met")

    def test_plateau_does_not_claim_target_success(self):
        baseline = report(5.0)
        decisions = ValidationDecisions(options(early_stop=True), baseline)
        decisions.update(baseline, 0, False)
        for iteration in range(1, 5):
            self.assertIsNone(decisions.update(baseline, iteration, True)["reason"])
        result = decisions.update(baseline, 5, True)
        self.assertEqual(result["reason"], "plateau")
        self.assertFalse(result["target_met"])

    def test_small_improvements_accumulate_against_meaningful_anchor(self):
        decisions = ValidationDecisions(options(early_stop=True), report())
        decisions.update(report(), 0, False)
        self.assertEqual(decisions.update(report(.995), 100, True)["stagnant_evals"], 1)
        self.assertEqual(decisions.update(report(.985), 200, True)["stagnant_evals"], 0)

    def test_hand_or_head_regression_rejects_lower_core_error(self):
        for key in ENDPOINT_KEYS:
            with self.subTest(key=key):
                decisions = ValidationDecisions(options(), report())
                decisions.update(report(), 0, False)
                candidate = report(.5)
                candidate["clips"]["walk/one.npz"][key] *= 1.06
                self.assertFalse(decisions.update(candidate, 100, True)["improved"])

    def test_endpoint_rejected_progress_prevents_false_plateau_but_not_selection_guard(self):
        decisions = ValidationDecisions(options(early_stop=True, stop_on_target=False), report())
        decisions.update(report(), 0, False)
        for iteration in range(1, 9):
            candidate = report(1.0 - .05 * iteration)
            candidate["clips"]["walk/one.npz"]["hand_ori_mean_rad"] *= 1.2
            result = decisions.update(candidate, iteration, iteration >= 3)
            self.assertFalse(result["valid"])
            self.assertFalse(result["endpoint_ok"])
            self.assertFalse(result["improved"])
            self.assertTrue(result["meaningful_improvement"])
            self.assertEqual(result["stagnant_evals"], 0)
            self.assertIsNone(result["reason"])
        self.assertEqual(decisions.best_iteration, 0)
        restored = ValidationDecisions(decisions.options, report())
        restored.load_state_dict(deepcopy(decisions.state_dict()))
        # Remaining at a lower but endpoint-invalid error really is a plateau.
        for iteration in range(9, 14):
            result = restored.update(candidate, iteration, True)
        self.assertEqual(result["reason"], "plateau")
        self.assertEqual(restored.best_iteration, 0)

    def test_incomplete_episodes_cannot_reset_plateau_by_hiding_tracking_error(self):
        decisions = ValidationDecisions(options(early_stop=True, stop_on_target=False), report())
        decisions.update(report(), 0, False)
        for iteration in range(1, 6):
            candidate = report(1.0 - .1 * iteration)
            candidate["clips"]["walk/one.npz"]["completion_rate"] = .9
            result = decisions.update(candidate, iteration, True)
            self.assertFalse(result["meaningful_improvement"])
        self.assertEqual(result["reason"], "plateau")

    def test_disabling_target_stop_does_not_prime_emergency_before_maturity(self):
        decisions = ValidationDecisions(options(early_stop=True, stop_on_target=False), report())
        decisions.update(report(), 0, False)
        candidate = report(1.3)
        self.assertIsNone(decisions.update(candidate, 1, False)["reason"])
        self.assertIsNone(decisions.update(candidate, 2, False)["reason"])
        self.assertEqual(decisions.bad_evals, 0)
        self.assertIsNone(decisions.update(candidate, 2000, True)["reason"])
        self.assertEqual(decisions.update(candidate, 2050, True)["reason"], "validation_regression")

    def test_safety_stop_waits_for_maturity(self):
        decisions = ValidationDecisions(options(early_stop=True), report())
        decisions.update(report(), 0, False)
        bad = report()
        bad["clips"]["bow/two.npz"].update(completion_rate=.8, abnormal_termination_rate=.2)
        self.assertIsNone(decisions.update(bad, 100, False)["reason"])
        self.assertIsNone(decisions.update(bad, 200, False)["reason"])
        self.assertEqual(decisions.bad_evals, 0)
        self.assertIsNone(decisions.update(bad, 2000, True)["reason"])
        self.assertEqual(decisions.update(bad, 2050, True)["reason"], "validation_regression")

    def test_score_drawdown_can_recover_without_stopping_or_replacing_best(self):
        decisions = ValidationDecisions(options(early_stop=True, stop_on_target=False,
                                               stop_on_score_regression=False), report())
        decisions.update(report(), 0, False)
        for iteration in range(1, 7):
            # A lower mean must not hide a regressed motion in selection.
            candidate = report(.1)
            candidate["clips"]["walk/one.npz"] = report(1.3)["clips"]["walk/one.npz"]
            result = decisions.update(candidate, iteration, False)
            self.assertTrue(result["score_regressed"])
            self.assertFalse(result["abnormal_regressed"])
            self.assertFalse(result["improved"])
            self.assertFalse(result["valid"])
            self.assertIsNone(result["reason"])
            self.assertEqual(decisions.bad_evals, 0)
        self.assertEqual(decisions.best_iteration, 0)
        self.assertTrue(decisions.update(report(.8), 7, False)["improved"])
        self.assertEqual(decisions.best_iteration, 7)

    def test_oscillation_does_not_reset_plateau_without_new_progress(self):
        decisions = ValidationDecisions(options(early_stop=True, stop_on_target=False,
                                               stop_on_score_regression=False), report())
        decisions.update(report(), 0, False)
        for iteration, scale in enumerate((1.4, 1.1, 1.3, 1.0, 1.2), 1):
            result = decisions.update(report(scale), iteration, True)
            self.assertFalse(result["meaningful_improvement"])
            self.assertEqual(result["stagnant_evals"], iteration)
            self.assertEqual(result["reason"], "plateau" if iteration == 5 else None)
        self.assertEqual(decisions.best_iteration, 0)

    def test_new_progress_after_drawdown_resets_plateau(self):
        decisions = ValidationDecisions(options(early_stop=True, stop_on_target=False,
                                               stop_on_score_regression=False), report())
        decisions.update(report(), 0, False)
        for iteration, scale in enumerate((1.4, 1.2, .98), 1):
            result = decisions.update(report(scale), iteration, True)
            self.assertIsNone(result["reason"])
        self.assertTrue(result["meaningful_improvement"])
        self.assertEqual(result["stagnant_evals"], 0)

    def test_disabling_score_stop_preserves_abnormal_stop_after_maturity_only(self):
        decisions = ValidationDecisions(options(early_stop=True, stop_on_target=False,
                                               stop_on_score_regression=False), report())
        decisions.update(report(), 0, False)
        # Ignored score regressions and immature abnormal evaluations must not
        # prime the emergency streak.
        decisions.update(report(1.4), 1, False)
        bad = report(.9)
        bad["clips"]["bow/two.npz"].update(completion_rate=.8, abnormal_termination_rate=.2)
        first = decisions.update(bad, 2, False)
        self.assertTrue(first["abnormal_regressed"])
        self.assertFalse(first["score_regressed"])
        self.assertIsNone(first["reason"])
        self.assertEqual(decisions.bad_evals, 0)
        self.assertIsNone(decisions.update(bad, 2000, True)["reason"])
        self.assertEqual(decisions.update(bad, 2050, True)["reason"], "validation_regression")

    def test_plateau_progress_is_independent_of_best_per_motion_regression_guard(self):
        decisions = ValidationDecisions(options(early_stop=True, stop_on_target=False,
                                               stop_on_score_regression=False), report())
        decisions.update(report(), 0, False)
        for iteration in range(1, 7):
            candidate = report(.7 - .1 * iteration)
            candidate["clips"]["walk/one.npz"] = report(1.3)["clips"]["walk/one.npz"]
            result = decisions.update(candidate, iteration, True)
            self.assertTrue(result["score_regressed"])
            self.assertFalse(result["valid"])
            self.assertFalse(result["improved"])
            self.assertTrue(result["meaningful_improvement"])
            self.assertEqual(result["stagnant_evals"], 0)
            self.assertIsNone(result["reason"])
        self.assertEqual(decisions.best_iteration, 0)
        for iteration in range(7, 12):
            result = decisions.update(candidate, iteration, True)
        self.assertEqual(result["reason"], "plateau")
        self.assertEqual(decisions.best_iteration, 0)

    def test_missing_score_switch_preserves_historical_stopping(self):
        old = options(early_stop=True)
        old.pop("stop_on_score_regression")
        decisions = ValidationDecisions(old, report())
        decisions.update(report(), 0, False)
        self.assertIsNone(decisions.update(report(1.3), 1, False)["reason"])
        self.assertIsNone(decisions.update(report(1.3), 2, False)["reason"])
        self.assertIsNone(decisions.update(report(1.3), 3, True)["reason"])
        self.assertEqual(decisions.update(report(1.3), 4, True)["reason"], "validation_regression")

    def test_per_motion_regression_cannot_replace_safety_reference(self):
        decisions = ValidationDecisions(options(early_stop=True), report())
        decisions.update(report(), 0, False)
        candidate = report(.1)
        candidate["clips"]["walk/one.npz"] = report(1.3)["clips"]["walk/one.npz"]
        result = decisions.update(candidate, 100, True)
        self.assertFalse(result["improved"])  # Better mean cannot hide an unsafe motion.
        self.assertEqual(decisions.bad_evals, 1)
        self.assertEqual(decisions.update(candidate, 200, True)["reason"], "validation_regression")

    def test_selection_alone_never_stops_on_stagnation_or_regression(self):
        decisions = ValidationDecisions(options(select_best=True), report())
        decisions.update(report(), 0, False)
        for iteration in range(10):
            self.assertIsNone(decisions.update(report(2), iteration + 1, True)["reason"])

    def test_report_requires_exact_coverage_and_finite_physical_metrics(self):
        decisions = ValidationDecisions(options(), report())
        partial = report()
        partial["clips"].pop("bow/two.npz")
        with self.assertRaises(ValueError):
            decisions.update(partial, 1, True)
        bad = report()
        bad["clips"]["walk/one.npz"]["joint_pos_mae_rad"] = float("nan")
        with self.assertRaises(FloatingPointError):
            decisions.update(bad, 1, True)

    def test_motion_specific_targets_and_resume_counters(self):
        source = report()
        source["clips"]["walk/one.npz"]["body_pos_mean_m"] = .02
        decisions = ValidationDecisions(options(early_stop=True, motion_thresholds={
            "walk/one.npz": {"body_pos_mean_m": .025}}), source)
        decisions.update(source, 0, False)
        self.assertTrue(decisions.update(source, 100, True)["target_met"])
        restored = ValidationDecisions(decisions.options, source)
        restored.load_state_dict(deepcopy(decisions.state_dict()))
        self.assertEqual(restored.update(source, 200, True)["stagnant_evals"], 2)

    def test_invalid_options_rejected(self):
        for changes in ({"early_stop": "false"}, {"stop_on_target": "false"},
                        {"stop_on_target": 0}, {"stop_on_score_regression": "false"},
                        {"stop_on_score_regression": 0}, {"eval_seeds": [42, 42]},
                        {"endpoint_regression_max": float("inf")},
                        {"distribution_ready_iter": -1}, {"eval_every_iters": 0}):
            with self.subTest(changes=changes), self.assertRaises((ValueError, TypeError)):
                validate_options(options(**changes))


class MotionAndMaturityTests(unittest.TestCase):
    def dataset(self, root, name):
        path = Path(root) / name
        (path / "motions/sub").mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps({"motions_subdir": "motions", "timestep": .02}))
        for relative in ("one.npz", "sub/two.npz"):
            np.savez(path / "motions" / relative, qpos=np.zeros((10, 28)), fps=50.)
        return path

    def test_panel_uses_current_task_selectors_and_all_datasets(self):
        with tempfile.TemporaryDirectory() as root:
            first, second = self.dataset(root, "motion-a"), self.dataset(root, "motion-b")
            (first / "selection.txt").write_text("# fixed view\nsub/two.npz\n")
            cfg = {"one": {"path": str(first), "filenames_path": "selection.txt"},
                   "two": {"path": str(second)}}
            panel = motion_panel(cfg, .02)
            self.assertEqual([case.name for case in panel],
                             ["motion-a/sub/two.npz", "motion-b/one.npz", "motion-b/sub/two.npz"])
            self.assertTrue(all(case.frames == 10 and len(case.sha256) == 64 for case in panel))

    def test_subdirectory_and_file_paths_do_not_expand_to_entire_dataset(self):
        with tempfile.TemporaryDirectory() as root:
            path = self.dataset(root, "clips")
            panel = motion_panel({"view": {"path": str(path / "motions/sub")}}, .02)
            self.assertEqual([case.name for case in panel], ["clips/sub/two.npz"])
            panel = motion_panel({"view": {"path": str(path / "motions/one.npz")}}, .02)
            self.assertEqual([case.name for case in panel], ["clips/one.npz"])

    def test_missing_motion_rejected_and_repeated_motion_deduplicated(self):
        with tempfile.TemporaryDirectory() as root:
            path = self.dataset(root, "clips")
            with self.assertRaises(FileNotFoundError):
                motion_panel({"view": {"path": str(path), "filenames": ["missing.npz"]}}, .02)
            entry = {"path": str(path), "filenames": ["one.npz"]}
            self.assertEqual(len(motion_panel({"a": entry, "b": entry}, .02)), 1)

    def test_reward_maturity_ignores_redundant_final_point_and_disabled_term(self):
        task = {"reward": {"loco": {"foot": {"enabled": True}}},
                "reward_weight_schedule": [{"group": "loco", "term": "foot",
                    "points": [[0, .5], [500, 1], [3500, 2], [10000, 2]]}]}
        self.assertEqual(last_reward_change(task), 3500)
        task["reward"]["loco"]["foot"]["enabled"] = False
        self.assertEqual(last_reward_change(task), 0)

    def test_probability_overrides_upper_body_default(self):
        self.assertFalse(uses_random_upper({"use_motion_upper_body": True, "upper_motion_probability": 1.}))
        self.assertFalse(uses_random_upper({"use_motion_upper_body": False, "upper_motion_probability": 1.}))
        self.assertTrue(uses_random_upper({"use_motion_upper_body": True, "upper_motion_probability": .5}))
        self.assertTrue(uses_random_upper({"use_motion_upper_body": False}))

    def test_random_curriculum_requires_real_stable_updates(self):
        control = TrainingControl.__new__(TrainingControl)
        control.options = options(min_iters=300)
        control.reward_ready = 3700
        control.random_upper, control.adaptive = True, False
        control.env = SimpleNamespace(command_manager=SimpleNamespace(position_scale=.8))
        control.decisions = ValidationDecisions(control.options, report())
        control.iteration = 4000
        self.assertFalse(control._eligible())
        control.env.command_manager.position_scale = 1.
        self.assertFalse(control._eligible())
        control.iteration = 4200
        self.assertTrue(control._eligible())
        control.random_upper = False  # Motion-only tasks do not wait for random scale.
        control.env.command_manager.position_scale = .1
        self.assertTrue(control._eligible())

    def test_fingerprint_changes_with_dataset_or_actor_configuration(self):
        cfg = {"task": {"num_envs": 16, "name": "L0"}, "algo": {"width": 256},
               "training_control": options()}
        first = panel_fingerprint(cfg, [])
        cfg["task"]["num_envs"] = 32
        self.assertEqual(first, panel_fingerprint(cfg, []))
        cfg["algo"]["width"] = 128
        self.assertNotEqual(first, panel_fingerprint(cfg, []))
        case = MotionCase("clips/one.npz", "/local/clips", "one.npz", 10, "a" * 64)
        self.assertNotEqual(panel_fingerprint(cfg, []), panel_fingerprint(cfg, [case]))


class FirstEpisodeTests(unittest.TestCase):
    def values(self, values):
        return {key: torch.tensor(values) for key in (*ERROR_KEYS, *ENDPOINT_KEYS)}

    def test_root_position_timeout_is_abnormal_and_terminal_frame_is_included(self):
        metrics = FirstEpisodeMetrics(2, torch.tensor([10, 10]))
        metrics.update(self.values([1., 1.]), torch.tensor([False, False]), {})
        metrics.update(self.values([3., 5.]), torch.tensor([True, True]), {
            "motion_timeout": torch.tensor([True, True]),
            "root_pos_error": torch.tensor([False, True]),
            "root_z_error": torch.tensor([False, True])})
        metrics.update(self.values([100., 100.]), torch.tensor([True, True]), {
            "motion_timeout": torch.tensor([True, True])})  # Auto-reset episodes ignored.
        result = metrics.summary()
        self.assertEqual(result["body_pos_mean_m"], 2.5)
        self.assertEqual(result["completion_rate"], .5)
        self.assertEqual(result["abnormal_termination_rate"], .5)
        self.assertEqual(result["termination_causes"]["root_z_error"], .5)
        self.assertAlmostEqual(result["progress"], .2)

    def test_short_horizon_never_reports_full_progress_or_completion(self):
        metrics = FirstEpisodeMetrics(1, torch.tensor([100]))
        for _ in range(10):
            metrics.update(self.values([.1]), torch.tensor([False]), {})
        result = metrics.summary()
        self.assertAlmostEqual(result["progress"], .1)
        self.assertEqual(result["completion_rate"], 0.)
        self.assertEqual(result["unfinished_rate"], 1.)


class WallTimeTests(unittest.TestCase):
    def test_budget_validation_and_backward_compatible_default(self):
        old = options()
        old.pop('max_train_seconds')
        validate_options(old)
        for value in (0, 1, 0.5):
            validate_options(options(max_train_seconds=value))
        for value in (-1, True, '10', float('inf'), float('nan')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_options(options(max_train_seconds=value))

    def test_expired_budget_stops_without_starting_another_evaluation(self):
        control = TrainingControl.__new__(TrainingControl)
        control.options = options(max_train_seconds=10)
        control.started_at = 100.0
        control.stop_reason = control.error = None
        control._bad_on_any_rank = lambda bad: bad
        control._evaluate = Mock(side_effect=AssertionError('no evaluation after deadline'))
        policy = torch.nn.Linear(2, 1)
        with patch('mimic_lite_learning.training_control_runtime.time.monotonic', return_value=111):
            metrics = control.after_update(policy, {}, 1, Mock())
        self.assertEqual(control.stop_reason, 'time_budget')
        self.assertEqual(metrics['early_stop/time_budget'], 1)
        control._evaluate.assert_not_called()
        with torch.no_grad():
            policy.weight.fill_(float('nan'))
        control.after_update(policy, {}, 2, Mock())
        self.assertEqual(control.stop_reason, 'nonfinite')

    def test_time_budget_publishes_evaluated_best_and_finite_last(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            control = TrainingControl.__new__(TrainingControl)
            control.main, control.iteration, control.started_at = True, 51, 100.0
            control.options = options(select_best=True, max_train_seconds=10)
            control.stage_dir, control.directory = root, root / 'training_control'
            control.best_checkpoint = root / 'checkpoint_best.pt'
            control.best_checkpoint.write_text('evaluated at 50')
            control.stop_reason, control.error, control.last_valid = 'time_budget', None, None
            def save(policy, name):
                path = root / (name + '.pt')
                path.write_text('finite at 51')
                return str(path)
            with patch('mimic_lite_learning.training_control_runtime.time.monotonic', return_value=111):
                control.finalize(Mock(), save)
            status = json.loads((control.directory / 'status.json').read_text())
            self.assertEqual(status['reason'], 'time_budget')
            self.assertEqual(status['elapsed_train_seconds'], 11)
            self.assertEqual((root / 'checkpoint_latest.pt').read_text(), 'evaluated at 50')
            self.assertEqual((root / 'checkpoint_last.pt').read_text(), 'finite at 51')


class CheckpointTests(unittest.TestCase):
    def test_nonfinite_optimizer_is_rejected_even_when_weights_are_finite(self):
        policy = torch.nn.Linear(2, 1)
        policy.opt_policy = SimpleNamespace(state={0: {"exp_avg": torch.tensor(float("inf"))}})
        self.assertFalse(finite_policy(policy))
        policy.opt_policy.state[0]["exp_avg"] = torch.tensor(0.)
        self.assertTrue(finite_policy(policy))

    def test_disabled_or_transfer_mode_does_not_restore_extra_curriculum(self):
        env = Mock()
        for cfg in ({"training_control": options()},
                    {"training_control": options(early_stop=True), "checkpoint_load_mode": "transfer"}):
            restore_environment(env, cfg, {"training_control": {"iteration": 100}}, "source.pt")
        env.set_progress.assert_not_called()

    def test_resume_restores_actual_iteration_and_curriculum(self):
        command = SimpleNamespace(position_scale=torch.tensor(.1))
        env = SimpleNamespace(command_manager=command, set_progress=Mock())
        state = {"iteration": 600, "curriculum": {"position_scale": torch.tensor(.8)}}
        restore_environment(env, {"training_control": options(early_stop=True),
                            "checkpoint_load_mode": "resume"}, {"training_control": state}, "source.pt")
        env.set_progress.assert_called_once_with(600)
        self.assertAlmostEqual(float(command.position_scale), .8)
        self.assertEqual(env._training_control_checkpoint_path, "source.pt")

    def test_latest_interface_chooses_best_but_keeps_last_for_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            control = TrainingControl.__new__(TrainingControl)
            control.main, control.iteration = True, 600
            control.options = options(select_best=True)
            control.stage_dir = root
            control.directory = root / "training_control"
            control.best_checkpoint = root / "checkpoint_best.pt"
            control.best_checkpoint.write_text("best at 500")
            control.stop_reason = "plateau"
            control.error = None
            control.last_valid = None
            def save(policy, name):
                path = root / "files" / (name + ".pt")
                path.parent.mkdir(exist_ok=True)
                path.write_text("last at 600")
                return str(path)
            control.finalize(Mock(), save)
            self.assertEqual((root / "checkpoint_latest.pt").read_text(), "best at 500")
            self.assertEqual((root / "checkpoint_last.pt").read_text(), "last at 600")
            status = json.loads((control.directory / "status.json").read_text())
            self.assertEqual(status["actual_iteration"], 600)
            self.assertEqual(status["selected_kind"], "best")
            control.stop_reason, control.error = "nonfinite", "bad gradient"
            fail_if_saved = Mock(side_effect=AssertionError("must not save corrupt weights"))
            control.finalize(Mock(), fail_if_saved)
            fail_if_saved.assert_not_called()
            self.assertEqual((root / "checkpoint_last.pt").read_text(), "last at 600")


class EvaluationConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("eval_training_control", PROJECT / "scripts/eval_training_control.py")
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_skipped_actor_load_cannot_be_scored_as_real_checkpoint(self):
        saved = {"actor": {"weight": torch.tensor([1., 2.])},
                 "vecnorms": {"mean": torch.tensor([.3])}}
        actual = deepcopy(saved)
        policy = Mock()
        policy.state_dict.return_value = actual
        self.module.verify_loaded_actor(policy, {"policy": saved})
        actual["actor"]["weight"][0] = 9.
        with self.assertRaisesRegex(ValueError, "not loaded exactly"):
            self.module.verify_loaded_actor(policy, {"policy": saved})

    def test_isolated_evaluation_preserves_training_and_deployment_contract(self):
        source = OmegaConf.create({
            "headless": False, "seed": 7, "device": "cuda:0",
            "checkpoint_path": "initial.pt", "checkpoint_load_mode": "resume",
            "app": {"headless": False, "enable_cameras": True},
            "algo": {"pace_enabled": True, "star_enabled": True, "in_keys": ["policy", "command", "priv"]},
            "training_control": options(early_stop=True, select_best=True),
            "task": {"num_envs": 1024, "max_episode_length": 20, "enable_cameras": True,
                "sim": {"step_dt": .005}, "input": {"action_delay": [1, 3], "action_alpha": [.8, 1.]},
                "observation": {"policy": {"history": [0, 1, 2, 3, 4, 8, 16]}},
                "command": {"use_motion_upper_body": False, "upper_motion_probability": .5,
                    "motion_cfgs": {"training": {"path": "/local/train"}},
                    "start_from_zero": False, "rewind_prob": .3},
                "reward": {"loco": {"foot": {"weight": 1.}}},
                "reward_weight_schedule": [{"group": "loco", "term": "foot", "points": [[0, 1], [100, 2]]}]}})
        before = OmegaConf.to_container(source)
        case = {"dataset": "/local/clips", "filename": "sub/one.npz", "frames": 114}
        evaluation = self.module.evaluation_config(source, case, Path("actual.pt"), 42)
        self.assertEqual(OmegaConf.to_container(source), before)
        for field in ("input", "observation", "sim"):
            self.assertEqual(evaluation.task[field], source.task[field])
        self.assertFalse(evaluation.task.command.use_motion_upper_body)
        self.assertEqual(evaluation.task.command.upper_motion_probability, .5)
        self.assertEqual(evaluation.algo.in_keys, source.algo.in_keys)
        self.assertEqual(evaluation.task.command.motion_cfgs.selection.filenames, ["sub/one.npz"])
        self.assertTrue(evaluation.task.command.eval_at_full_curriculum)
        self.assertFalse(enabled(evaluation))
        self.assertEqual(evaluation.checkpoint_load_mode, "eval")
        self.assertGreater(evaluation.task.max_episode_length, case["frames"])


if __name__ == "__main__":
    unittest.main()
