"""Diagnostic accounting, no-op defaults, trace lifecycle and overlap semantics."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from active_adaptation.utils.profiling import ScopedTimer
from active_adaptation.utils.training_profile import IterationProfiler, StageRecorder

spec = importlib.util.spec_from_file_location("profile_summary", Path(__file__).resolve().parents[1] /
                                            "scripts/summarize_training_profile.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name) / "profiling"

    def test_disabled_does_not_create_files_or_start_profiler(self):
        with patch("torch.profiler.profile") as factory:
            profiler = IterationProfiler(directory=self.folder)
            with profiler.iteration(10):
                with ScopedTimer("disabled_test"):
                    pass
            profiler.close()
        factory.assert_not_called()
        self.assertFalse(self.folder.exists())
        self.assertIsNone(ScopedTimer._observer)

    def test_exclusive_time_preserves_repeated_paths_and_sums_to_root(self):
        record = StageRecorder()
        record.enter("iteration", 0.)
        record.enter("a", 1.)
        record.enter("shared", 2.)
        record.exit("shared", 3.)
        record.exit("a", 4.)
        record.enter("b", 4.)
        record.enter("shared", 5.)
        record.exit("shared", 7.)
        record.exit("b", 8.)
        record.enter("a", 8.)
        record.exit("a", 9.)
        record.exit("iteration", 10.)
        rows = {tuple(r["path"]): r for r in record.result()}
        self.assertEqual(sum(r["exclusive_s"] for r in rows.values()), 10.)
        self.assertEqual(rows["iteration", "a"]["calls"], 2)
        self.assertEqual(rows["iteration", "a"]["exclusive_s"], 3.)
        self.assertEqual(rows["iteration", "b", "shared"]["inclusive_s"], 2.)

    def test_exception_restores_observer_and_records_failed_iteration(self):
        profiler = IterationProfiler({"enabled": True, "warmup_iters": 0, "measure_iters": 1}, self.folder)
        with self.assertRaisesRegex(ValueError, "expected"):
            with profiler.iteration(7):
                with ScopedTimer("error_test"):
                    raise ValueError("expected")
        self.assertIsNone(ScopedTimer._observer)
        self.assertEqual(ScopedTimer._stack, [])
        profiler.close()
        data = json.loads((self.folder / "summary.json").read_text())
        self.assertFalse(data["complete"])
        self.assertEqual(data["measured_iterations"], 0)

    def test_warmup_and_outside_are_excluded_and_trace_windows_are_bounded(self):
        profiler = IterationProfiler({"enabled": True, "warmup_iters": 1, "measure_iters": 2,
                                     "trace_iters": 2, "trace_windows": 2, "trace_gap_iters": 1}, self.folder)
        self.assertEqual([profiler._phase(i)[0] for i in range(9)],
                         ["warmup", "measure", "measure", "trace", "trace", "outside", "trace", "trace", "outside"])
        for i in range(3):
            with profiler.iteration(i):
                with ScopedTimer("sample_test"):
                    pass
        profiler.close()
        data = json.loads((self.folder / "summary.json").read_text())
        self.assertEqual(data["measured_iterations"], 2)
        self.assertFalse(data["complete"])
        self.assertAlmostEqual(sum(r["exclusive_wall_percent"] for r in data["stages"]), 100, delta=2)

    def test_cpu_trace_lifecycle_exports_once_and_has_iteration_annotation(self):
        profiler = IterationProfiler({"enabled": True, "warmup_iters": 0, "measure_iters": 1,
                                     "trace_iters": 1, "trace_windows": 1}, self.folder)
        for i in range(2):
            with profiler.iteration(i):
                with ScopedTimer("traced_test"):
                    import torch
                    torch.ones(2).add_(1)
        profiler.close()
        data = json.loads((self.folder / "summary.json").read_text())
        self.assertTrue(data["complete"])
        self.assertEqual(data["traces"], ["trace_0.json.gz"])
        import gzip
        with gzip.open(self.folder / data["traces"][0], "rt") as stream:
            trace = summary.analyze_trace(json.load(stream))
        self.assertEqual(trace["iterations"], 1)
        self.assertIsNone(trace["gpu_busy_ms"])

    def test_overlapping_gpu_events_are_unioned_and_correlated_to_stage(self):
        def event(name, cat, start, duration, **args):
            return {"ph": "X", "tid": 1, "name": name, "cat": cat,
                    "ts": start, "dur": duration, "args": args}
        trace = {"traceEvents": [event("phase::iteration", "user_annotation", 0, 100),
                  event("phase::simulation_step", "user_annotation", 10, 20),
                  event("cuGraphLaunch", "cuda_driver", 11, 5, correlation=1),
                  event("cuStreamSynchronize", "cuda_driver", 80, 10),
                  event("physics", "kernel", 20, 50, correlation=1),
                  event("physics2", "kernel", 50, 30, correlation=1)]}
        result = summary.analyze_trace(trace)
        self.assertEqual(result["gpu_busy_wall_percent"], 60)
        self.assertEqual(result["explicit_sync_api_ms"], .01)
        self.assertEqual(result["gpu_graph_launch_calls"], 1)
        self.assertEqual(result["gpu_by_host_stage"][0]["path"], ["iteration", "simulation_step"])
        self.assertEqual(result["gpu_by_host_stage"][0]["busy_ms"], .06)
        stage = next(r for r in result["main_thread_api_by_host_stage"] if r["path"][-1] == "simulation_step")
        self.assertEqual(stage["launch_api_ms"], .005)

    def test_synchronous_timer_mode_is_rejected(self):
        with patch.dict("os.environ", AA_PROFILE_SYNC_TIMERS="1"):
            with self.assertRaisesRegex(ValueError, "AA_PROFILE_SYNC_TIMERS"):
                IterationProfiler({"enabled": True}, self.folder)

    def test_guard_break_is_not_a_successful_update(self):
        profiler = IterationProfiler({"enabled": True, "warmup_iters": 0, "measure_iters": 1}, self.folder)
        with profiler.iteration(0):
            profiler.mark_incomplete("nonfinite")
        profiler.close()
        data = json.loads((self.folder / "summary.json").read_text())
        self.assertEqual(data["measured_iterations"], 0)
        self.assertFalse(data["complete"])

    def test_partial_trace_is_not_complete_even_when_one_file_was_saved(self):
        profiler = IterationProfiler({"enabled": True, "warmup_iters": 0, "measure_iters": 1,
                                     "trace_iters": 2, "trace_windows": 1}, self.folder)
        for i in range(2):
            with profiler.iteration(i):
                pass
        profiler.close()
        data = json.loads((self.folder / "summary.json").read_text())
        self.assertEqual(len(data["traces"]), 1)
        self.assertFalse(data["complete"])

    def test_cpu_operator_self_time_excludes_nested_operators(self):
        rows = summary.cpu_operator_summary([
            {"name": "parent", "ts": 0, "dur": 100},
            {"name": "child", "ts": 10, "dur": 20},
            {"name": "child", "ts": 40, "dur": 30}])
        rows = {r["name"]: r for r in rows}
        self.assertEqual(rows["parent"]["self_host_ms"], .05)
        self.assertEqual(rows["child"]["calls"], 2)


if __name__ == "__main__":
    unittest.main()
