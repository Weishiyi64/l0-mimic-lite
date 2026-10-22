"""GPU admission depends on available VRAM, not exclusive process ownership."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_batch_lower_recovery as recovery
import train_emotion_lr_trial as trial


class TrainingGpuMemoryTests(unittest.TestCase):
    def test_desktop_with_enough_memory_is_admitted_without_querying_compute_jobs(self):
        with patch.object(recovery.subprocess, "run") as smi, \
             patch.object(recovery.subprocess, "check_output", return_value="GPU-desktop, 14138\n") as query:
            self.assertEqual(recovery.check_gpu("0"), 14138)
            smi.assert_called_once_with(["nvidia-smi"], check=True)
            query.assert_called_once_with(["nvidia-smi", "-i", "0", "--query-gpu=uuid,memory.free",
                                           "--format=csv,noheader,nounits"], text=True)

    def test_memory_threshold_is_inclusive_and_insufficient_memory_reports_values(self):
        with patch.object(recovery.subprocess, "run"), \
             patch.object(recovery.subprocess, "check_output", return_value="GPU-desktop, 4096"):
            self.assertEqual(recovery.check_gpu("GPU-desktop", 4096), 4096)
            with self.assertRaisesRegex(RuntimeError, "4096 MiB free; requires at least 12288 MiB"):
                recovery.check_gpu("GPU-desktop", 12288)

    def test_invalid_or_unavailable_memory_is_not_treated_as_free(self):
        for reply, error in (("GPU-a, 14000\nGPU-b, 14000", ValueError),
                             ("GPU-a, N/A", RuntimeError), ("", ValueError)):
            with self.subTest(reply=reply), patch.object(recovery.subprocess, "run"), \
                 patch.object(recovery.subprocess, "check_output", return_value=reply):
                with self.assertRaises(error):
                    recovery.check_gpu("0")
        with patch.object(recovery.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "nvidia-smi")):
            with self.assertRaises(subprocess.CalledProcessError):
                recovery.check_gpu("0")

    def test_nonpositive_threshold_fails_before_gpu_query(self):
        with patch.object(recovery.subprocess, "run") as smi:
            for value in (0, -1):
                with self.assertRaises(ValueError):
                    recovery.check_gpu("0", value)
            smi.assert_not_called()

    def fixture(self, root):
        base = root / "base.pt"
        base.write_bytes(b"checkpoint fixture")
        args = SimpleNamespace(experiment_root=root, gpu="0", min_free_gpu_mb=12288, eval_min_free_gpu_mb=4096)
        plan = {"checkpoint": str(base), "checkpoint_sha256": hashlib.sha256(base.read_bytes()).hexdigest(),
                "files": {}, "compare_experiments": ["/old/motion"]}
        return args, plan

    def test_trial_uses_smaller_threshold_for_smoke_and_comparison(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args, plan = self.fixture(root)
            commands = []
            def run(command, log):
                command = list(map(str, command))
                commands.append(command)
                if "total_iters=2" not in command and command[1].endswith("/train.py"):
                    status = root / "train/training_control/status.json"
                    status.parent.mkdir(parents=True)
                    status.write_text(json.dumps({"reason": "budget_exhausted"}))
            with patch.object(trial, "record_source"), patch.object(trial, "finite_checkpoint"), \
                 patch.object(trial, "check_gpu") as gpu, patch.object(trial, "run", side_effect=run):
                trial.train(args, plan)
            self.assertEqual(gpu.call_args_list, [call("0", 4096), call("0", 4096), call("0", 12288)])
            compare = commands[1]
            self.assertEqual(compare[compare.index("--min-free-gpu-mb") + 1], "4096")

    def test_duplicate_trial_is_rejected_before_gpu_work(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args, plan = self.fixture(root)
            with (root / ".trial.lock").open("a") as lock, patch.object(trial, "check_gpu") as gpu:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, "trial is already running"):
                    trial.train(args, plan)
                gpu.assert_not_called()


if __name__ == "__main__":
    unittest.main()
