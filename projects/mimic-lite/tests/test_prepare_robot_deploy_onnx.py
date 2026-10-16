from __future__ import annotations

import sys
from pathlib import Path
import unittest

import onnx
from onnx import TensorProto, helper


DEPLOY_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "deploy"
sys.path.insert(0, str(DEPLOY_SCRIPTS))

from prepare_robot_deploy_onnx import _rename_graph_value


class PrepareRobotDeployOnnxTests(unittest.TestCase):
    def test_renames_command_short_input_and_node_reference(self):
        graph = helper.make_graph(
            [helper.make_node("Identity", ["command_short"], ["action"])],
            "policy",
            [helper.make_tensor_value_info("command_short", TensorProto.FLOAT, [240])],
            [helper.make_tensor_value_info("action", TensorProto.FLOAT, [240])],
        )
        model = helper.make_model(graph)

        _rename_graph_value(model, "command_short", "command")

        self.assertEqual(model.graph.input[0].name, "command")
        self.assertEqual(model.graph.node[0].input[0], "command")
        onnx.checker.check_model(model)


if __name__ == "__main__":
    unittest.main()
