"""Exercise the real queue and completion flow without launching GPUs."""
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import train_emotion_batch as batch


class EmotionGPUDispatchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="gpu dispatch ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.gpus = [f"GPU-test-{uuid.uuid4().hex}" for _ in range(3)]
        for gpu in self.gpus:
            self.addCleanup(self.lock_path(gpu).unlink, missing_ok=True)

    def lock_path(self, gpu):
        return Path(f"/tmp/mimic-lite-{os.getuid()}-{gpu}.lock")

    def test_fast_gpu_takes_remaining_queue_without_waiting_for_slow_gpus(self):
        started = threading.Barrier(3, timeout=10)
        release = threading.Event()
        mutex = threading.Lock()
        active, seen, results = set(), set(), []

        def execute(row, gpu):
            with mutex:
                self.assertNotIn(gpu, active)
                self.assertNotIn(row, seen)
                active.add(gpu)
                seen.add(row)
            if row < 3:
                started.wait()
            if row < 2:
                self.assertTrue(release.wait(10), "Idle GPU did not drain the remaining queue")
            if row == 31:
                release.set()
            with mutex:
                active.remove(gpu)
            return {"motion": row, "gpu": gpu}

        batch.dispatch_motions(list(range(32)), self.gpus, execute, results.append)
        self.assertEqual(seen, set(range(32)))
        self.assertEqual(sorted(Counter(r["gpu"] for r in results).values()), [1, 1, 30])

    def test_three_gpu_batch_keeps_child_environments_isolated_and_skips_completed(self):
        rows = []
        for i in range(32):
            exp = self.root / "calm" / f"clip{i}"
            exp.mkdir(parents=True)
            rows.append({"key": f"calm/clip{i}", "experiment": str(exp)})
        plan = {"missing": [], "motions": rows}
        args = SimpleNamespace(batch_root=self.root, recipe="test", gpu="0", gpus=["0", "1", "2"],
                               min_free_gpu_mb=12288)
        barrier = threading.Barrier(3, timeout=10)
        mutex = threading.Lock()
        seen_gpus, launches, devices = set(), [], {}

        def run(command, log, *, env):
            gpu = env["CUDA_VISIBLE_DEVICES"]
            self.assertIn(gpu, self.gpus)
            for key in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "MIMIC_LITE_LOCAL_ASSETS_ONLY"):
                self.assertEqual(env[key], "1")
            exp = log.parent.parent
            smoke = "total_iters=2" in command
            with mutex:
                launches.append((exp.name, smoke, gpu))
                first = gpu not in seen_gpus
                seen_gpus.add(gpu)
                if smoke:
                    devices[exp.name] = gpu
                self.assertEqual(devices[exp.name], gpu)
            if first:
                barrier.wait()
            if not smoke:
                (exp / "train").mkdir()
                (exp / "train/checkpoint_latest.pt").write_bytes(b"finite checkpoint fixture")
                batch.write_json(exp / "train/training_control/status.json",
                                 {"reason": "plateau", "actual_updates": 2550})

        def resolve(command, **kwargs):
            return self.gpus[int(command[2])] + "\n"

        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="parent-value"), \
             patch.object(batch, "verify_plan"), patch.object(batch, "record_source"), \
             patch.object(batch.subprocess, "check_output", side_effect=resolve), \
             patch.object(batch, "check_gpu"), patch.object(batch, "finite_checkpoint"), \
             patch.object(batch, "run", side_effect=run):
            batch.train_prepared(args, plan)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "parent-value")
            self.assertEqual(len(launches), 64)
            batch.train_prepared(args, plan)
            self.assertEqual(len(launches), 64, "Completed motions must not train again")
        outcomes = json.loads((self.root / "outcomes.json").read_text())
        self.assertEqual({r["motion"] for r in outcomes}, {r["key"] for r in rows})
        self.assertEqual({r["gpu"] for r in outcomes}, set(self.gpus))
        launch = next((self.root / "records").glob("launch_*/gpu_dispatch.json"))
        dispatch = json.loads(launch.read_text())
        self.assertEqual(dispatch["gpus"], self.gpus)
        self.assertEqual(dispatch["max_parallel_motions"], 3)
        self.assertEqual(dispatch["motions"], [r["key"] for r in rows])

    def test_busy_lock_or_insufficient_memory_blocks_before_any_motion_launch(self):
        args = SimpleNamespace(batch_root=self.root, recipe="test", gpu="0", gpus=["0", "1", "2"],
                               min_free_gpu_mb=12288)
        plan = {"missing": [], "motions": [{"key": "calm/clip"}]}
        with patch.object(batch, "verify_plan"), \
             patch.object(batch, "resolve_gpus", return_value=self.gpus), \
             patch.object(batch, "record_source"), \
             patch.object(batch, "check_gpu") as check, \
             patch.object(batch, "train_motion") as train:
            with self.lock_path(self.gpus[0]).open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    batch.train_prepared(args, plan)
            check.assert_not_called()
            train.assert_not_called()
            check.side_effect = RuntimeError("GPU has insufficient free memory")
            with self.assertRaisesRegex(RuntimeError, "insufficient free memory"):
                batch.train_prepared(args, plan)
            train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
