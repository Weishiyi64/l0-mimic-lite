from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch import nn

MIMIC_LITE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = MIMIC_LITE_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from convert_roa_student_checkpoint import (
    _require_roa_student,
    copy_parameters_by_order,
)


class RoaStudentConvertTests(unittest.TestCase):
    def test_require_roa_student_accepts_roa_keys(self):
        _require_roa_student(
            {
                "encoder_student": {},
                "actor_student": {},
                "critic": {},
            }
        )

    def test_require_roa_student_rejects_mimic_lite_actor(self):
        with self.assertRaisesRegex(KeyError, "already has a mimic_lite_ppo actor"):
            _require_roa_student(
                {
                    "actor": {},
                    "encoder_student": {},
                    "actor_student": {},
                }
            )

    def test_copy_parameters_by_order_matches_shapes(self):
        src = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))
        dst = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))
        with torch.no_grad():
            for param in src.parameters():
                param.uniform_(-1.0, 1.0)
        copy_parameters_by_order(
            [param.detach().clone() for param in src.parameters()],
            dst.parameters(),
            "encoder_student",
        )
        for src_param, dst_param in zip(src.parameters(), dst.parameters()):
            self.assertTrue(torch.equal(src_param, dst_param))

    def test_copy_parameters_by_order_rejects_count_mismatch(self):
        dst = nn.Linear(4, 2)
        with self.assertRaisesRegex(ValueError, "tensor count"):
            copy_parameters_by_order(
                [torch.ones(2, 4), torch.ones(2), torch.ones(1)],
                dst.parameters(),
                "actor_student",
            )

    def test_copy_parameters_by_order_rejects_shape_mismatch(self):
        dst = nn.Linear(4, 2)
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            copy_parameters_by_order(
                [torch.ones(3, 2), torch.ones(2)],
                dst.parameters(),
                "critic",
            )


if __name__ == "__main__":
    unittest.main()

