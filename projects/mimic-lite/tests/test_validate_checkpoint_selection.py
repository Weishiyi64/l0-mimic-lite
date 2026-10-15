"""CPU checks for opt-in checkpoint selection and legacy CLI precedence."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/validate_pretrained_finetune.sh"


class ValidationCheckpointSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="validate checkpoint ")
        self.addCleanup(self.temp.cleanup)
        self.exp = Path(self.temp.name)
        self.env = dict(os.environ, CONDA_SH="/missing/conda.sh")
        self.env.pop("TUNED_PT", None)

    def run_script(self, *args):
        return subprocess.run(["bash", str(SCRIPT), "--exp", str(self.exp), *args],
                              env=self.env, text=True, capture_output=True, timeout=10)

    def selected(self, *args):
        result = self.run_script(*args, "--print-config")
        self.assertEqual(result.returncode, 0, result.stderr)
        line = next(line for line in result.stdout.splitlines() if line.startswith("TUNED_PT="))
        return shlex.split(line.split("=", 1)[1])[0]

    def test_default_and_explicit_path_keep_legacy_precedence(self):
        self.assertEqual(self.selected(), str(self.exp / "train/checkpoint_latest.pt"))
        self.env["TUNED_PT"] = str(self.exp / "environment model.pt")
        self.assertEqual(self.selected(), self.env["TUNED_PT"])
        explicit = str(self.exp / "explicit model.pt")
        self.assertEqual(self.selected("--tuned-pt", explicit), explicit)

    def test_kind_overrides_environment_and_handles_spaces(self):
        self.env["TUNED_PT"] = "/stale/other-task.pt"
        for kind in ("latest", "best", "last"):
            with self.subTest(kind=kind):
                self.assertEqual(self.selected("--checkpoint", kind),
                                 str(self.exp / "train" / f"checkpoint_{kind}.pt"))
        self.assertFalse((self.exp / "train").exists())

    def test_conflicting_explicit_options_are_rejected_in_either_order(self):
        for args in (("--checkpoint", "best", "--tuned-pt", "/model.pt"),
                     ("--tuned-pt", "/model.pt", "--checkpoint", "best")):
            with self.subTest(args=args):
                result = self.run_script(*args, "--print-config")
                self.assertEqual(result.returncode, 2)
                self.assertIn("Cannot combine", result.stderr)

    def test_invalid_or_missing_kind_is_rejected_before_activation(self):
        for args in (("--checkpoint",), ("--checkpoint", "unknown")):
            with self.subTest(args=args):
                result = self.run_script(*args)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("conda.sh", result.stderr)

    def test_missing_empty_or_dangling_best_never_falls_back_to_latest(self):
        train = self.exp / "train"
        train.mkdir()
        (train / "checkpoint_latest.pt").write_text("valid latest")
        best = train / "checkpoint_best.pt"
        for state in ("missing", "empty", "dangling"):
            with self.subTest(state=state):
                if state == "empty":
                    best.touch()
                elif state == "dangling":
                    best.unlink()
                    best.symlink_to("missing.pt")
                result = self.run_script("--checkpoint", "best")
                self.assertEqual(result.returncode, 2)
                self.assertIn("no fallback", result.stderr)
                self.assertNotIn("conda.sh", result.stderr)


if __name__ == "__main__":
    unittest.main()
