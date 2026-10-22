"""Focused blocking-batch scheduling, historical best, resume, and GPU mapping checks."""

from copy import deepcopy
import json
import os
import signal
from pathlib import Path
import tempfile
import subprocess
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import torch

from test_training_control import options, report
from mimic_lite_learning.training_control import ValidationDecisions, validate_options
from mimic_lite_learning.training_control_runtime import TrainingControl, evaluation_environment


class BatchedControlTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.policy = torch.nn.Linear(1, 1)
        self.control = self.make_control()

    def make_control(self, iteration=0):
        control = TrainingControl.__new__(TrainingControl)
        control.options = options(eval_every_iters=300, eval_checkpoint_interval=100, eval_seed_workers=3,
                                  min_iters=2000, select_best=True)
        control.main, control.iteration, control.start_iteration = True, iteration, iteration
        control.started_at, control.budget = time.monotonic(), 5000
        control.stop_reason = control.error = None
        control.stage_dir, control.directory = self.root, self.root / "training_control"
        control.directory.mkdir(exist_ok=True)
        control.best_checkpoint = self.root / "checkpoint_best.pt"
        control.last_valid = self.root / f"checkpoint_{iteration}.pt"
        control.pending_evaluations = []
        control.fingerprint = "fixed configuration"
        control.decisions = ValidationDecisions(control.options, report())
        control.reward_ready, control.random_upper, control.adaptive = 0, False, False
        control.env = SimpleNamespace(command_manager=SimpleNamespace(position_scale=.1))
        control._bad_on_any_rank = lambda bad: bad
        control._evaluate = Mock(side_effect=lambda path, label: report({100: .5, 200: .8}.get(
            torch.load(path, weights_only=False)["training_control"]["iteration"], .9)))
        return control

    def save(self, policy, name, **kwargs):
        path = self.root / f"{name}.pt"
        control = self.control
        state = {"policy": {"weight": policy.weight.detach().clone(), "last_iter": control.iteration},
                 "env": {"marker": control.iteration}, "cfg": {},
                 "training_control": control.checkpoint_state("best" if name.startswith("checkpoint_best_") else "state")}
        torch.save(state, path)
        return str(path)

    def update(self, iteration, last=False):
        with torch.no_grad():
            self.policy.weight.fill_(iteration)
        return self.control.after_update(self.policy, {}, iteration, self.save, last_update=last)

    def test_no_evaluation_before_300_and_best_keeps_historical_weights(self):
        for iteration in (50, 100, 150, 200, 249, 299):
            self.update(iteration)
        self.control._evaluate.assert_not_called()
        self.assertEqual([e["iteration"] for e in self.control.pending_evaluations], [100, 200])
        metrics = self.update(300)
        self.assertEqual([call.args[1] for call in self.control._evaluate.call_args_list],
                         ["iteration_100", "iteration_200", "iteration_300"])
        best = torch.load(self.control.best_checkpoint, weights_only=False)
        self.assertEqual(best["policy"]["weight"].item(), 100)
        self.assertEqual(best["env"]["marker"], 100)
        self.assertEqual(best["training_control"]["iteration"], 100)
        self.assertEqual(best["training_control"]["decisions"]["best_iteration"], 100)
        self.assertEqual(best["training_control"]["pending_evaluations"], [])
        self.assertEqual(metrics["selection/evaluated_iteration"], 300)
        last = torch.load(self.control.last_valid, weights_only=False)
        self.assertEqual(last["policy"]["weight"].item(), 300)
        self.assertEqual(last["training_control"]["pending_evaluations"], [])

    def test_nondivisible_final_update_flushes_tail_once(self):
        self.update(100)
        self.update(200)
        self.update(250, last=True)
        self.assertEqual([call.args[1] for call in self.control._evaluate.call_args_list],
                         ["iteration_100", "iteration_200", "iteration_250"])
        self.assertFalse(self.control.pending_evaluations)

    def test_historical_eligibility_is_not_replaced_by_batch_iteration(self):
        self.control.options["min_iters"] = 250
        for iteration in (100, 200, 300):
            self.update(iteration)
        rows = [json.loads(line) for line in (self.control.directory / "history.jsonl").read_text().splitlines()]
        self.assertEqual([row["eligible"] for row in rows], [False, False, True])
        self.assertEqual([row["observed_iteration"] for row in rows], [300, 300, 300])

    def test_early_stop_does_not_consume_later_candidates(self):
        self.control.options.update(early_stop=True, min_iters=0, patience_evals=1, stop_on_target=False)
        self.control.decisions.update(report(), 0, eligible=False)
        self.control._evaluate.side_effect = lambda path, label: report()
        for iteration in (100, 200, 300):
            self.update(iteration)
        self.assertEqual(self.control.stop_reason, "plateau")
        self.assertEqual(self.control._evaluate.call_count, 1)
        self.assertEqual(self.control.iteration, 300)
        self.assertEqual([e["iteration"] for e in self.control.pending_evaluations], [200, 300])

    def test_resume_drains_saved_candidates_before_current_resume_check(self):
        self.update(100)
        self.update(200)
        self.control.iteration = 250
        source = Path(self.save(self.policy, "checkpoint_250"))
        state = torch.load(source, weights_only=False)
        self.control = self.make_control(iteration=250)
        self.control.env._training_control_resume = state["training_control"]
        self.control.env._training_control_checkpoint_path = str(source)
        self.control.initialize(self.policy, self.save)
        self.assertIsNone(self.control.error)
        self.assertEqual([call.args[1] for call in self.control._evaluate.call_args_list],
                         ["iteration_100", "iteration_200", "resume"])
        self.assertFalse(self.control.pending_evaluations)
        self.assertEqual(self.control.decisions.best_iteration, 100)

    def test_fresh_initialization_keeps_baseline_and_publishes_best(self):
        self.control.initialize(self.policy, self.save)
        self.assertIsNone(self.control.error)
        self.assertEqual([call.args[1] for call in self.control._evaluate.call_args_list], ["baseline"])
        self.assertEqual(self.control.decisions.best_iteration, 0)
        self.assertTrue(self.control.best_checkpoint.is_file())
        self.assertEqual(self.control.pending_evaluations, [])

    def test_old_checkpoint_without_pending_field_still_resumes(self):
        self.control.initialize(self.policy, self.save)
        self.control.iteration = 50
        self.control.decisions.stagnant_evals = 2
        source = Path(self.save(self.policy, "checkpoint_50"))
        state = torch.load(source, weights_only=False)
        state["training_control"].pop("pending_evaluations")
        torch.save(state, source)
        self.control = self.make_control(iteration=50)
        self.control.env._training_control_resume = state["training_control"]
        self.control.env._training_control_checkpoint_path = str(source)
        self.control.initialize(self.policy, self.save)
        self.assertIsNone(self.control.error)
        self.assertEqual([call.args[1] for call in self.control._evaluate.call_args_list], ["resume"])
        self.assertEqual(self.control.decisions.stagnant_evals, 2)
        self.assertFalse(self.control.pending_evaluations)

    def test_snapshot_itself_contains_a_resolvable_resume_candidate(self):
        self.update(100)
        state = torch.load(self.control.last_valid, weights_only=False)
        self.control._restore_pending_evaluations(state["training_control"])
        self.assertEqual(Path(self.control.pending_evaluations[0]["checkpoint"]), self.control.last_valid)

    def test_modified_or_missing_candidate_is_rejected_on_resume(self):
        self.update(100)
        state = {"pending_evaluations": deepcopy(self.control.pending_evaluations)}
        self.control.last_valid.write_bytes(b"changed checkpoint")
        with self.assertRaisesRegex(ValueError, "hash"):
            self.control._restore_pending_evaluations(state)
        self.control.last_valid.unlink()
        self.control.env._training_control_checkpoint_path = str(self.root / "resume.pt")
        with self.assertRaises(FileNotFoundError):
            self.control._restore_pending_evaluations(state)

    def test_new_options_are_opt_in_and_must_be_valid(self):
        validate_options(options())
        validate_options(self.control.options)
        for changes in ({"eval_checkpoint_interval": 101}, {"eval_checkpoint_interval": 0},
                        {"eval_seed_workers": 0}, {"eval_seed_workers": True},
                        {"eval_worker_gpu_mb": 0}, {"eval_worker_gpu_mb": -1},
                        {"eval_worker_gpu_mb": True}, {"eval_worker_gpu_mb": 1024.5},
                        {"eval_worker_gpu_mb": float("inf")},
                        {"eval_gpu_reserve_mb": -1}, {"eval_gpu_reserve_mb": False},
                        {"eval_gpu_reserve_mb": float("nan")}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_options({**self.control.options, **changes})
        validate_options({**self.control.options, "eval_gpu_reserve_mb": 0})

    def test_real_evaluate_entry_uses_assigned_gpu_and_reduces_workers_for_memory(self):
        self.update(100)
        self.control.options.update(eval_worker_gpu_mb=2048, eval_gpu_reserve_mb=512)
        self.control.env.device = "cuda:0"
        self.control.cases = []
        process = MagicMock()
        process.__enter__.return_value = process
        process.wait.return_value = 0
        def launch(command, **kwargs):
            Path(command[command.index("--output") + 1]).write_text(json.dumps(report()))
            return process
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-motion-B"}), \
                patch("torch.cuda.empty_cache"), patch("torch.cuda.mem_get_info", return_value=(5 * 1024**3, 16 * 1024**3)), \
                patch("mimic_lite_learning.training_control_runtime.subprocess.Popen", side_effect=launch) as popen:
            TrainingControl._evaluate(self.control, self.control.last_valid, "worker_memory")
        command = popen.call_args.args[0]
        self.assertEqual(command[command.index("--workers") + 1], "2")
        self.assertEqual(popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-motion-B")
        self.assertTrue(popen.call_args.kwargs["start_new_session"])

    def test_minimum_free_memory_is_not_multiplied_by_seed_count(self):
        self.update(100)
        self.control.env.device, self.control.cases = "cuda:0", []
        process = MagicMock()
        process.__enter__.return_value = process
        process.wait.return_value = 0

        def launch(command, **kwargs):
            Path(command[command.index("--output") + 1]).write_text(json.dumps(report()))
            return process

        for index, (free_mb, budget, reserve, expected) in enumerate((
            (4096, 1024, 512, 3),
            (5120, 1024, 512, 3),
            (5120, 2048, 512, 2),
            (4096, 2048, 512, 1),
            (5120, 1024, 4096, 1),
            (4096, 1024, 0, 3),
        )):
            self.control.options.update(eval_worker_gpu_mb=budget, eval_gpu_reserve_mb=reserve)
            with self.subTest(free_mb=free_mb, budget=budget, reserve=reserve), \
                    patch("torch.cuda.empty_cache"), \
                    patch("torch.cuda.mem_get_info", return_value=(free_mb * 1024**2, 16 * 1024**3)), \
                    patch("mimic_lite_learning.training_control_runtime.subprocess.Popen", side_effect=launch) as popen, \
                    self.assertLogs(level="INFO") as logs:
                TrainingControl._evaluate(self.control, self.control.last_valid, f"budget_{index}")
            command = popen.call_args.args[0]
            self.assertEqual(command[command.index("--workers") + 1], str(expected))
            text = "\n".join(logs.output)
            self.assertIn(f"worker_budget={budget} MiB", text)
            self.assertIn(f"reserve={reserve} MiB", text)
            self.assertIn(f"free={free_mb} MiB", text)
            self.assertEqual("memory budget reduced" in text, expected < 3)

    def test_memory_gate_or_missing_room_for_one_worker_prevents_launch(self):
        self.control.env.device, self.control.cases = "cuda:0", []
        for free_mb, reserve in ((4095, 512), (5120, 5000)):
            self.control.options.update(eval_worker_gpu_mb=1024, eval_gpu_reserve_mb=reserve)
            with self.subTest(free_mb=free_mb, reserve=reserve), \
                    patch("torch.cuda.empty_cache"), \
                    patch("torch.cuda.mem_get_info", return_value=(free_mb * 1024**2, 16 * 1024**3)), \
                    patch("mimic_lite_learning.training_control_runtime.subprocess.Popen") as popen, \
                    self.assertRaisesRegex(RuntimeError, "worker_budget=1024"):
                TrainingControl._evaluate(self.control, self.control.last_valid, "insufficient_memory")
            popen.assert_not_called()

    def test_old_options_without_worker_memory_fields_remain_valid(self):
        old = dict(self.control.options)
        old.pop("eval_worker_gpu_mb")
        old.pop("eval_gpu_reserve_mb")
        validate_options(old)

    def test_snapshot_save_failure_does_not_leave_an_invalid_pending_candidate(self):
        with self.assertLogs(level="ERROR"):
            self.control.after_update(self.policy, {}, 100, Mock(side_effect=OSError("disk full")))
        self.assertEqual(self.control.stop_reason, "evaluation_error")
        self.assertEqual(self.control.pending_evaluations, [])

    def test_parent_timeout_terminates_the_collectors_entire_process_group(self):
        self.update(100)
        self.control.env.device, self.control.cases = "cuda:0", []
        process = MagicMock()
        process.pid = 1234567
        process.__enter__.return_value = process
        process.wait.side_effect = [subprocess.TimeoutExpired("collector", 1800), 0, 0]
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-motion-A"}), \
                patch("torch.cuda.empty_cache"), patch("torch.cuda.mem_get_info", return_value=(12 * 1024**3, 16 * 1024**3)), \
                patch("mimic_lite_learning.training_control_runtime.subprocess.Popen", return_value=process), \
                patch("mimic_lite_learning.training_control_runtime.os.killpg") as kill, \
                self.assertRaises(subprocess.TimeoutExpired):
            TrainingControl._evaluate(self.control, self.control.last_valid, "parent_timeout")
        self.assertEqual([call.args for call in kill.call_args_list],
                         [(1234567, signal.SIGTERM), (1234567, signal.SIGKILL)])

    def test_failed_best_publication_preserves_previous_decisions_and_candidate(self):
        self.update(100)
        self.update(200)
        previous = deepcopy(self.control.decisions.state_dict())
        with patch.object(self.control, "_publish_evaluated_best", side_effect=OSError("disk full")), \
                self.assertLogs(level="ERROR"):
            self.update(300)
        self.assertEqual(self.control.stop_reason, "evaluation_error")
        self.assertEqual(self.control.decisions.state_dict(), previous)
        self.assertEqual([entry["iteration"] for entry in self.control.pending_evaluations], [100, 200, 300])


class EvaluationGPUAssignmentTests(unittest.TestCase):
    def test_masked_local_index_selects_only_its_physical_gpu(self):
        for mask in ("GPU-motion-A,GPU-motion-B", "2,6"):
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": mask, "RANK": "7", "LOCAL_RANK": "1",
                                         "WORLD_SIZE": "8", "MASTER_ADDR": "localhost"}):
                environment = evaluation_environment("cuda:1")
            self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], mask.split(",")[1])
            self.assertEqual((environment["RANK"], environment["LOCAL_RANK"], environment["WORLD_SIZE"]),
                             ("0", "0", "1"))
            self.assertNotIn("MASTER_ADDR", environment)

    def test_single_gpu_uuid_is_inherited_without_reassignment(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-motion-A"}):
            self.assertEqual(evaluation_environment("cuda:0")["CUDA_VISIBLE_DEVICES"], "GPU-motion-A")

    def test_unmasked_device_index_is_pinned_explicitly(self):
        with patch.dict(os.environ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertEqual(evaluation_environment("cuda:3")["CUDA_VISIBLE_DEVICES"], "3")


if __name__ == "__main__":
    unittest.main()
