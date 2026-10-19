"""CPU tests for deferred emotion-batch ONNX export."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    "export_emotion_batch_onnx", SCRIPTS / "export_emotion_batch_onnx.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class EmotionBatchExportTests(unittest.TestCase):
    def test_completed_requires_every_planned_motion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = {"motions": [{"key": "fearful/a"}, {"key": "sad/b"}]}
            self.assertFalse(MODULE.completed(root, plan))
            (root / "outcomes.json").write_text(
                json.dumps([{"motion": "fearful/a"}]), encoding="utf-8"
            )
            self.assertFalse(MODULE.completed(root, plan))
            (root / "outcomes.json").write_text(
                json.dumps([{"motion": "fearful/a"}, {"motion": "sad/b"}]),
                encoding="utf-8",
            )
            self.assertTrue(MODULE.completed(root, plan))

    def test_v5_config_rejects_non_v5_robot(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "evaluation.yaml"
            config.write_text("task:\n  robot:\n    name: l0_v2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "l0_v5_wbc_pd"):
                MODULE.validate_v5_config(config)

    def test_run_logged_raises_and_keeps_output(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "command.log"
            result = type("Result", (), {"returncode": 7, "stdout": "failed\n"})()
            with patch.object(MODULE.subprocess, "run", return_value=result):
                with self.assertRaisesRegex(RuntimeError, "exit 7"):
                    MODULE.run_logged(["false"], log, {})
            self.assertEqual(log.read_text(), "failed\n")


if __name__ == "__main__":
    unittest.main()
