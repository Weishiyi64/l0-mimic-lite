"""CPU aggregation and real subprocess checks; no CUDA environment is created."""

import hashlib
import importlib.util
import json
import os
import signal
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "parallel_training_evaluation", PROJECT / "scripts/eval_training_control_parallel.py")
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


FAKE_WORKER = '''import argparse, hashlib, json, os, time
from pathlib import Path
p = argparse.ArgumentParser()
for name in ("config", "panel", "checkpoint", "output"):
    p.add_argument("--" + name, type=Path)
p.add_argument("--seed", type=int)
a = p.parse_args()
a.output.with_suffix(".pid").write_text(str(os.getpid()))
mode = a.config.read_text()
if mode == "timeout":
    time.sleep(30)
if mode == "fail" and a.seed == 42:
    a.output.write_text(json.dumps({"error": "bad action", "error_kind": "nonfinite"}))
    raise SystemExit(1)
if mode == "fail":
    time.sleep(30)
if mode.startswith("cross:") and a.seed == 42:
    shared = Path(mode.split(":", 1)[1])
    (shared / os.environ["CUDA_VISIBLE_DEVICES"]).touch()
    while len(list(shared.glob("GPU-motion-*"))) < 2:
        time.sleep(.01)
if mode == "barrier" and a.seed in (42, 123):
    other = 123 if a.seed == 42 else 42
    while not (a.output.parent / ("seed_" + str(other) + ".pid")).exists():
        time.sleep(.01)
time.sleep(.05)
sample = {key: .1 for key in ("body_pos_mean_m", "joint_pos_mae_rad", "body_ori_mean_rad",
    "root_pos_mean_m", "hand_pos_mean_m", "hand_ori_mean_rad", "head_ori_mean_rad")}
sample.update(seed=a.seed, progress=1., first_episode_steps_mean=10., completion_rate=1.,
    abnormal_termination_rate=0., visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
clips = {case["name"]: dict(seeds=[sample], frames=case["frames"], sha256=case["sha256"])
         for case in json.loads(a.panel.read_text())}
a.output.write_text(json.dumps({"checkpoint": str(a.checkpoint.resolve()),
    "checkpoint_sha256": hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(), "clips": clips}))
'''


class ParallelEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.checkpoint = self.root / "checkpoint.pt"
        self.checkpoint.write_bytes(b"frozen checkpoint")
        self.digest = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        self.panel = [{"name": "clip/one.npz", "sha256": "a" * 64, "frames": 10}]
        self.seeds = [42, 123, 2026]

    def reports(self):
        reports = {}
        for i, seed in enumerate(self.seeds):
            sample = {key: .1 * (i + 1) for key in (*collector.ERROR_KEYS, *collector.ENDPOINT_KEYS)}
            sample.update(seed=seed, progress=.8 + .1 * i, first_episode_steps_mean=8 + i,
                          completion_rate=1 - .1 * i, abnormal_termination_rate=.05 * i)
            reports[seed] = {"checkpoint": str(self.checkpoint), "checkpoint_sha256": self.digest,
                             "clips": {"clip/one.npz": {"seeds": [sample], "frames": 10, "sha256": "a" * 64}}}
        return reports

    def merge(self, reports):
        return collector.merge_seed_reports(self.checkpoint, self.digest, self.panel, self.seeds, reports)

    def test_out_of_order_results_preserve_serial_aggregation(self):
        reports = self.reports()
        result = self.merge(dict(reversed(list(reports.items()))))["clips"]["clip/one.npz"]
        self.assertAlmostEqual(result["body_pos_mean_m"], .2)
        self.assertAlmostEqual(result["progress"], .9)
        self.assertEqual(result["completion_rate"], .8)
        self.assertEqual(result["abnormal_termination_rate"], .1)
        self.assertEqual([sample["seed"] for sample in result["seeds"]], self.seeds)

    def test_missing_seed_checkpoint_or_motion_mismatch_fails_closed(self):
        for mutation in (
            lambda reports: reports.pop(42),
            lambda reports: reports[42].update(checkpoint_sha256="wrong"),
            lambda reports: reports[42].update(checkpoint=str(self.root / "other.pt")),
            lambda reports: reports[42]["clips"].clear(),
            lambda reports: reports[42]["clips"]["clip/one.npz"].update(frames=11),
            lambda reports: reports[42]["clips"]["clip/one.npz"]["seeds"][0].update(seed=123),
        ):
            reports = self.reports()
            mutation(reports)
            with self.assertRaises(ValueError):
                self.merge(reports)

    def test_nonfinite_or_failed_seed_cannot_be_averaged_away(self):
        for key, value in (("body_pos_mean_m", float("nan")), ("progress", float("inf"))):
            reports = self.reports()
            reports[42]["clips"]["clip/one.npz"]["seeds"][0][key] = value
            with self.assertRaises(FloatingPointError):
                self.merge(reports)
        reports = self.reports()
        reports[42].update(error="NaN action", error_kind="nonfinite")
        with self.assertRaises(FloatingPointError):
            self.merge(reports)

    def run_fixture(self, mode, timeout=5):
        config, panel, worker = (self.root / name for name in ("config.txt", "panel.json", "worker.py"))
        config.write_text(mode)
        panel.write_text(json.dumps(self.panel))
        worker.write_text(FAKE_WORKER)
        return collector.run_workers(config, panel, self.checkpoint, self.root / "report.json",
                                     self.seeds, 2, timeout, worker_script=worker)

    def assert_children_reaped(self):
        for path in self.root.glob("*.pid"):
            with self.assertRaises(ProcessLookupError):
                os.kill(int(path.read_text()), 0)

    def test_real_workers_overlap_and_inherit_assigned_gpu_without_cuda(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-assigned-motion-A"}):
            result = self.run_fixture("barrier")
        samples = result["clips"]["clip/one.npz"]["seeds"]
        self.assertEqual({s["visible_devices"] for s in samples}, {"GPU-assigned-motion-A"})
        self.assertEqual(len({p.read_text() for p in self.root.glob("*.pid")}), 3)
        self.assert_children_reaped()

    def test_failure_reaps_sibling_workers(self):
        with self.assertRaises(FloatingPointError):
            self.run_fixture("fail")
        self.assert_children_reaped()

    def test_timeout_reaps_all_workers(self):
        with self.assertRaises(TimeoutError):
            self.run_fixture("timeout", timeout=.3)
        self.assert_children_reaped()

    def test_two_gpu_collectors_run_independently_with_separate_device_masks(self):
        shared = self.root / "shared"
        shared.mkdir()
        runner = self.root / "collector_runner.py"
        runner.write_text(
            "import importlib.util, sys\nfrom pathlib import Path\n"
            f"spec = importlib.util.spec_from_file_location('collector', {str(PROJECT / 'scripts/eval_training_control_parallel.py')!r})\n"
            "collector = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(collector)\n"
            "root = Path(sys.argv[1])\n"
            "report = collector.run_workers(root/'config.txt', root/'panel.json', root/'checkpoint.pt', "
            "root/'report.json', [42,123,2026], 2, 8, worker_script=root/'worker.py')\n"
            "collector.write_report(root/'report.json', report)\n")
        processes = []
        try:
            for gpu in ("GPU-motion-A", "GPU-motion-B"):
                root = self.root / gpu
                root.mkdir()
                (root / "config.txt").write_text(f"cross:{shared}")
                (root / "panel.json").write_text(json.dumps(self.panel))
                (root / "checkpoint.pt").write_bytes(b"checkpoint " + gpu.encode())
                (root / "worker.py").write_text(FAKE_WORKER)
                process = subprocess.Popen([sys.executable, str(runner), str(root)], start_new_session=True,
                                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OPENBLAS_NUM_THREADS="1"),
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                processes.append((gpu, root, process))
            for gpu, root, process in processes:
                output, _ = process.communicate(timeout=12)
                self.assertEqual(process.returncode, 0, output.decode())
                samples = json.loads((root / "report.json").read_text())["clips"]["clip/one.npz"]["seeds"]
                self.assertEqual({sample["visible_devices"] for sample in samples}, {gpu})
        finally:
            for _, _, process in processes:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                process.communicate()


if __name__ == "__main__":
    unittest.main()
