from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import onnxruntime as ort
import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential

from active_adaptation.learning.modules.vecnorm import VecNorm
from active_adaptation.utils.export import export_onnx


class _DevicePinnedIdentity(torch.nn.Module):
    """Replicate policy modules whose runtime device is a plain attribute."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.runtime_device = device

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + torch.zeros((), device=self.runtime_device)


class ExportOnnxDeviceTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA regression test")
    def test_export_preserves_policy_runtime_device(self):
        device = torch.device("cuda:0")
        module = TensorDictSequential(
            TensorDictModule(
                _DevicePinnedIdentity(device),
                in_keys=["command"],
                out_keys=["command"],
            ),
            TensorDictModule(
                VecNorm(4).to(device).eval(),
                in_keys=["command"],
                out_keys=["command"],
            ),
        ).to(device).eval()
        inputs = TensorDict(
            {"command": torch.tensor([[1.0, 2.0, 3.0, 4.0]], device=device)},
            batch_size=[1],
            device=device,
        )
        output_path = Path(tempfile.mkdtemp()) / "device-policy.onnx"

        export_onnx(module, inputs, str(output_path))

        session = ort.InferenceSession(
            str(output_path), providers=["CPUExecutionProvider"]
        )
        result = session.run(
            None,
            {session.get_inputs()[0].name: inputs["command"].cpu().numpy()},
        )[0]
        self.assertEqual(result.shape, (1, 4))


if __name__ == "__main__":
    unittest.main()
