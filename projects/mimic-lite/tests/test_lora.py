from __future__ import annotations

import importlib.util
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch
import torch.nn as nn

from mimic_lite_learning.lora import (
    LoRALinear,
    freeze_non_lora_actor_parameters,
    inject_lora_linear_layers,
)


SCRIPT = Path(__file__).parents[1] / "scripts" / "lora_checkpoint.py"
SPEC = importlib.util.spec_from_file_location("lora_checkpoint", SCRIPT)
assert SPEC and SPEC.loader
lora_checkpoint = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lora_checkpoint)


def make_actor() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(4, 8),
        nn.LayerNorm(8),
        nn.Mish(),
        nn.Linear(8, 8),
        nn.Mish(),
        nn.Linear(8, 8),
        nn.Mish(),
        nn.Linear(8, 8),
        nn.Mish(),
        nn.Linear(8, 8),
        nn.Mish(),
        nn.Linear(8, 8),
        nn.Mish(),
        nn.Linear(8, 3),
    )


class LoRATest(unittest.TestCase):
    def test_zero_delta_preserves_output_and_freezes_base(self):
        torch.manual_seed(7)
        actor = make_actor()
        sample = torch.randn(5, 4)
        expected = actor(sample).detach()
        injection = inject_lora_linear_layers(
            actor, rank=2, alpha=2.0, dropout=0.0, train_bias=True
        )
        freeze_non_lora_actor_parameters(
            actor,
            train_bias=True,
            train_layer_norm=True,
            train_actor_std=False,
        )

        self.assertEqual(len(injection.names), 7)
        torch.testing.assert_close(actor(sample), expected, rtol=0, atol=0)
        for module in actor.modules():
            if isinstance(module, LoRALinear):
                self.assertFalse(module.weight.requires_grad)
                self.assertTrue(module.lora_A.requires_grad)
                self.assertTrue(module.lora_B.requires_grad)

    def test_merge_checkpoint_matches_live_lora(self):
        torch.manual_seed(11)
        actor = make_actor()
        inject_lora_linear_layers(actor, rank=2, alpha=2.0)
        for module in actor.modules():
            if isinstance(module, LoRALinear):
                nn.init.normal_(module.lora_B, std=0.02)
        sample = torch.randn(6, 4)
        expected = actor(sample).detach()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "lora.pt"
            output = root / "merged.pt"
            torch.save({"policy": {"actor": actor.state_dict()}}, source)
            lora_checkpoint.cmd_merge(
                Namespace(
                    checkpoint=source,
                    output=output,
                    expected_layers=7,
                    verify_samples=32,
                )
            )
            merged_state = torch.load(output, map_location="cpu", weights_only=False)
            merged_actor = make_actor()
            merged_actor.load_state_dict(merged_state["policy"]["actor"])
            torch.testing.assert_close(merged_actor(sample), expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
