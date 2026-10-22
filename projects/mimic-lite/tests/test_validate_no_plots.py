"""Run the real two-layer shell CLI on CPU, stopping at the first GPU stage."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from test_validate_all import add, cmd, fixture
import experiment_state


class ValidationNoPlotsTests(unittest.TestCase):
    def test_real_dispatcher_and_validator_skip_reports_without_tensorboard(self):
        temporary, dispatcher, experiments, env = fixture()
        with temporary:
            scripts = dispatcher.parent
            validator = scripts / "validate_pretrained_finetune.sh"
            validator.write_text((SCRIPTS / validator.name).read_text())
            exp = add(experiments, "batch/calm/clip")
            root = scripts.parents[2]
            model = root / "l0_v5_description/mjcf/l0.xml"
            model.parent.mkdir(parents=True)
            model.write_text("mock model")
            conda = root / "conda.sh"
            conda.write_text("conda() { return 0; }\n")
            env.update(CONDA_SH=str(conda), MIMIC_LITE_PYTHON=sys.executable)
            fake_bin = Path(temporary.name) / "fake-bin"
            python = fake_bin / "python"
            python.write_text(f"#!{sys.executable}\n" + '''import os, subprocess, sys
from pathlib import Path
args = sys.argv[1:]
if args and args[0].endswith("eval.py"):
    print("EVAL_REACHED_WITHOUT_TENSORBOARD", flush=True)
    sys.exit(66)  # Stop before actual CUDA work.
if args and args[0].endswith("plot_pretrained_finetune.py"):
    print("PLOT_REQUESTED", flush=True)
    sys.exit(67)
if args and args[0] == "-":
    code = sys.stdin.read()
    if "torch" in code:
        assert "tensorboard" not in code, "--no-plots must not require TensorBoard at startup"
        sys.exit(0)
    if "numpy" in code:
        print("1")
        sys.exit(0)
    sys.exit(subprocess.run([REAL_PYTHON, *args], input=code, text=True).returncode)
sys.exit(subprocess.run([REAL_PYTHON, *args]).returncode)
'''.replace("REAL_PYTHON", repr(sys.executable)))
            python.chmod(0o755)
            for name in ("aa-discover-projects", "aa-project"):
                path = fake_bin / name
                path.write_text("#!/usr/bin/env bash\nexit 0\n")
                path.chmod(0o755)
            # Both fresh and overwrite invocations must bypass the real report
            # call. The deliberately missing train/tensorboard is not repaired.
            for options in (("--no-plots",), ("--overwrite", "--no-plots", "--plot-pdf")):
                with self.subTest(options=options):
                    result = cmd(dispatcher, experiments, env, *options, ok=False)
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn("EVAL_REACHED_WITHOUT_TENSORBOARD", result.stderr)
                    self.assertNotIn("PLOT_REQUESTED", result.stderr)
                    manifest = json.loads((exp / "records/validation_manifest.json").read_text())
                    self.assertFalse(manifest["inputs"]["plots"])
                    self.assertIsNone(manifest["plot_directory"])
                    self.assertFalse((exp / "train/tensorboard").exists())
            # Positive control: without --no-plots the report really is called.
            result = cmd(dispatcher, experiments, env, "--overwrite", ok=False)
            self.assertIn("PLOT_REQUESTED", result.stderr)
            self.assertNotIn("EVAL_REACHED_WITHOUT_TENSORBOARD", result.stderr)

    def test_no_plots_provenance_never_scans_event_directory(self):
        temporary, _, experiments, _ = fixture()
        with temporary:
            exp = add(experiments, "motion")
            original = Path.rglob
            def guarded(path, pattern):
                if path.name == "tensorboard":
                    raise AssertionError("TensorBoard accessed with --no-plots")
                return original(path, pattern)
            with patch.object(Path, "rglob", guarded):
                inputs = experiment_state.validation_inputs(exp, plots=False)
            self.assertFalse(inputs["plots"])
            self.assertFalse(any("tensorboard" in name for name in inputs["files"]))


if __name__ == "__main__":
    unittest.main()
