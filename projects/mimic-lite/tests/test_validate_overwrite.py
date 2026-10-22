"""CPU-only checks for validation cleanup and the real shell admission guards."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "projects/mimic-lite/scripts"
VALIDATOR = SCRIPTS / "validate_pretrained_finetune.sh"
SOURCE = VALIDATOR.read_text()
START = SOURCE.index('if "$OVERWRITE"; then\n  # Check inputs')
END = SOURCE.index('\ndone\n', SOURCE.index('for run in evaluation ', START)) + 6
OUTPUT_PREPARATION = SOURCE[START:END]


class ValidationOverwriteTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="validate overwrite ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.exp = self.root / "experiment"
        self.exp.mkdir()
        self.env = dict(os.environ, EXP=str(self.exp), ROOT=str(ROOT), OVERWRITE="true",
                        TUNED_PT=str(self.exp / "train/checkpoint_latest.pt"),
                        PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}")

    def write(self, name, content="preserve"):
        path = self.exp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def clean(self):
        return subprocess.run([sys.executable, str(SCRIPTS / "experiment_state.py"),
                               "reset-validation", "--exp", str(self.exp)],
                              text=True, capture_output=True, timeout=10)

    def prepare(self, **settings):
        env = self.env | settings
        return subprocess.run(["bash", "-c", "set -euo pipefail\n"
                               'check_checkpoint() { return "${CHECKPOINT_RC:-0}"; }\n'
                               'check_gpu() { return "${GPU_RC:-0}"; }\n' + OUTPUT_PREPARATION],
                              env=env, text=True, capture_output=True, timeout=10)

    def test_cleanup_removes_validation_outputs_and_preserves_other_files(self):
        obsolete = [
            "evaluation/base_summary.json", "play_base/run.log", "play_tuned/run.log",
            "export/run.log", "bundle/policy.onnx", "analysis/old_plot.pdf",
            "onnx/policy.onnx", "onnx/policy.yaml", "onnx/reference_motion.onnx",
            "records/base_eval.log", "records/tuned_eval.log", "records/base_play.log",
            "records/tuned_play.log", "records/export.log", "records/sim2sim.log",
            "records/policy_source.txt", "records/validation_manifest.json",
            "records/.validate_all_success", "records/.validate_all_recovery_path",
            "videos/base_play.mp4", "videos/tuned_play.mp4", "videos/base_vs_tuned.mp4",
            "videos/old-task_sim2sim_ghost.mp4",
        ]
        kept = ["train/checkpoint_100.pt", "configs/preparation.json", "records/train.log",
                "records/training_outcome.json", "videos/custom.mp4", "onnx/custom.onnx",
                ".batch_train_success", ".validate_all.lock", ".validate.lock"]
        for name in obsolete + kept:
            self.write(name)
        latest = self.exp / "train/checkpoint_latest.pt"
        latest.symlink_to("checkpoint_100.pt")
        result = self.prepare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(all(not (self.exp / name).exists() for name in obsolete))
        self.assertTrue(all((self.exp / name).read_text() == "preserve" for name in kept))
        self.assertTrue(latest.is_symlink())
        self.assertEqual(latest.read_text(), "preserve")
        # Cleanup also works for an experiment without any previous validation.
        self.assertEqual(self.clean().returncode, 0)

    def test_default_refusal_and_failed_preflight_do_not_remove_results(self):
        old = self.write("evaluation/base_summary.json")
        marker = self.write("records/.validate_all_success")
        for settings in ({"OVERWRITE": "false"}, {"CHECKPOINT_RC": "1"}, {"GPU_RC": "1"}):
            with self.subTest(settings=settings):
                result = self.prepare(**settings)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(old.read_text(), "preserve")
                self.assertEqual(marker.read_text(), "preserve")

    def test_owned_output_symlinks_are_unlinked_without_touching_targets(self):
        protected = self.write("train/checkpoint_latest.pt")
        (self.exp / "evaluation").symlink_to(self.exp / "train", target_is_directory=True)
        (self.exp / "bundle").symlink_to(self.root / "missing")
        (self.exp / "onnx").mkdir()
        (self.exp / "onnx/policy.onnx").symlink_to(protected)
        result = self.clean()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(protected.read_text(), "preserve")
        for name in ("evaluation", "bundle", "onnx/policy.onnx"):
            self.assertFalse((self.exp / name).is_symlink())

    def test_shared_directory_symlinks_are_rejected_before_any_cleanup(self):
        old = self.write("evaluation/base_summary.json")
        shared = self.root / "shared"
        shared.mkdir()
        for name in ("records", "videos", "onnx"):
            with self.subTest(name=name):
                link = self.exp / name
                link.symlink_to(shared, target_is_directory=True)
                result = self.clean()
                self.assertEqual(result.returncode, 2)
                self.assertIn("symlink", result.stderr)
                self.assertEqual(old.read_text(), "preserve")
                link.unlink()

    def test_print_config_and_invalid_modes_do_not_modify_experiment(self):
        old = self.write("evaluation/base_summary.json")
        for flags, expected in (([], "false"), (["--overwrite"], "true")):
            result = subprocess.run(["bash", str(VALIDATOR), "--exp", str(self.exp),
                                     "--print-config", *flags],
                                    env=self.env, text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"OVERWRITE={expected}", result.stdout)
            self.assertEqual(old.read_text(), "preserve")
        result = subprocess.run(["bash", str(VALIDATOR), "--overwrite", "--plots-only"],
                                env=self.env, text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Cannot combine", result.stderr)
        self.assertFalse((self.exp / ".validate.lock").exists())

    def test_direct_validation_honors_target_lock_before_cleanup(self):
        old = self.write("evaluation/base_summary.json")
        with (self.exp / ".validate.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = subprocess.run(["bash", str(VALIDATOR), "--exp", str(self.exp), "--overwrite"],
                                    env=self.env, text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 75, result.stderr)
        self.assertIn("holds the lock", result.stderr)
        self.assertEqual(old.read_text(), "preserve")


if __name__ == "__main__":
    unittest.main()
