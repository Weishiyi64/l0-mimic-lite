"""Check validation's native ABI and alias parity on small CPU ONNX actors."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/validate_pretrained_finetune.sh"
SOURCE = SCRIPT.read_text()
START = SOURCE.index("python - <<'PY'\nimport os, shutil")
ALIAS_CHECK = SOURCE[START:].split("\n", 1)[1].split("\nPY\n", 1)[0]


class NativeOnnxValidationTests(unittest.TestCase):
    def run_actor(self, command="command_short", policy_dim=399, nonfinite=False):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "onnx").mkdir()
            src = root / "source.onnx"
            weight = np.full((policy_dim + 240, 21), np.nan if nonfinite else .01,
                             dtype=np.float32)
            graph = helper.make_graph([
                helper.make_node("Concat", ["policy", command], ["inputs"], axis=0),
                helper.make_node("MatMul", ["inputs", "weight"], ["action"]),
            ], "native_actor", [
                helper.make_tensor_value_info("policy", TensorProto.FLOAT, [policy_dim]),
                helper.make_tensor_value_info(command, TensorProto.FLOAT, [240]),
            ], [helper.make_tensor_value_info("action", TensorProto.FLOAT, [21])],
                [numpy_helper.from_array(weight, "weight")])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
            model.ir_version = 10
            onnx.save(model, src)
            src.with_suffix(".yaml").write_text("{}\n")
            return subprocess.run([sys.executable, "-c", ALIAS_CHECK], text=True,
                                  capture_output=True,
                                  env=dict(os.environ, POLICY_SOURCE=str(src), EXP=str(root)))

    def test_unbatched_native_actor_and_command_alias_pass(self):
        for command in ["command", "command_short"]:
            with self.subTest(command=command):
                result = self.run_actor(command=command)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("POLICY_INPUT_ALIAS_PARITY_PASS", result.stdout)

    def test_incorrect_observation_width_is_rejected(self):
        result = self.run_actor(policy_dim=400)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("AssertionError", result.stderr)

    def test_nonfinite_actions_are_rejected(self):
        result = self.run_actor(nonfinite=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("AssertionError", result.stderr)


if __name__ == "__main__":
    unittest.main()
