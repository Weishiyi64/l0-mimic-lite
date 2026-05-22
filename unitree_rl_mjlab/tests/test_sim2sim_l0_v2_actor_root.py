from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper


def _load_actor_module():
  script = Path(__file__).resolve().parents[1] / "scripts" / "sim2sim_l0_v2_actor.py"
  spec = importlib.util.spec_from_file_location("sim2sim_l0_v2_actor", script)
  assert spec is not None
  module = importlib.util.module_from_spec(spec)
  assert spec.loader is not None
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


def _write_onnx(path: Path, metadata: dict[str, str] | None = None) -> None:
  obs = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 114])
  actions = helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 21])
  graph = helper.make_graph([], "policy", [obs], [actions])
  model = helper.make_model(graph)
  for key, value in (metadata or {}).items():
    prop = model.metadata_props.add()
    prop.key = key
    prop.value = value
  onnx.save(model, path)


class MetadataFallbackTest(unittest.TestCase):
  def test_policy_metadata_falls_back_to_bundled_onnx_in_same_run_dir(self):
    module = _load_actor_module()
    with tempfile.TemporaryDirectory() as tmp:
      tmp_path = Path(tmp)
      policy_path = tmp_path / "policy.onnx"
      bundled_path = tmp_path / "2026-05-13_19-47-28_stage3_distill_feet_ground.onnx"
      _write_onnx(policy_path)
      _write_onnx(
        bundled_path,
        {
          "joint_names": "left_hip_pitch_joint",
          "observation_names": "command,base_ang_vel",
          "default_joint_pos": "0.0",
          "joint_stiffness": "1.0",
          "joint_damping": "0.1",
          "action_scale": "0.5",
        },
      )

      metadata = module._load_metadata_with_fallback(policy_path)

      self.assertEqual(metadata["joint_names"], "left_hip_pitch_joint")
      self.assertEqual(metadata["action_scale"], "0.5")


class MotorLimitTest(unittest.TestCase):
  def test_motor_velocity_limits_use_l0_v2_joint_motor_types(self):
    module = _load_actor_module()

    self.assertAlmostEqual(
      module._motor_velocity_limit_for_joint("left_hip_roll_joint"),
      3.768,
    )
    self.assertAlmostEqual(
      module._motor_velocity_limit_for_joint("right_knee_joint"),
      53.407,
    )
    self.assertAlmostEqual(
      module._motor_velocity_limit_for_joint("neck_pitch_joint"),
      21.666,
    )

  def test_target_position_rate_limit_clips_per_joint_delta(self):
    module = _load_actor_module()
    previous = np.array([0.0, 1.0], dtype=np.float64)
    desired = np.array([10.0, -10.0], dtype=np.float64)
    velocity_limits = np.array([2.0, 5.0], dtype=np.float64)

    limited = module._rate_limit_target_position(
      desired,
      previous,
      velocity_limits,
      0.1,
    )

    np.testing.assert_allclose(limited, np.array([0.2, 0.5]), rtol=0.0, atol=1e-8)


if __name__ == "__main__":
  unittest.main()
