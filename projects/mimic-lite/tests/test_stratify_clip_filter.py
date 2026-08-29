from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


MIMIC_LITE_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = MIMIC_LITE_ROOT / "mimic_lite" / "tasks" / "pace_star_roles.py"
SPEC = importlib.util.spec_from_file_location("pace_star_roles_filter", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
pace_star_roles = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pace_star_roles
SPEC.loader.exec_module(pace_star_roles)


class StratifyClipFilterTests(unittest.TestCase):
    def _write_payload(self, payload) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "clips.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_accepts_named_clip_id_list(self):
        path = self._write_payload({"clip_ids": ["a::0:10", "b::0:5"]})

        result = pace_star_roles.load_clip_filter(str(path))

        self.assertEqual(result, {"a::0:10", "b::0:5"})

    def test_rejects_duplicate_clip_ids(self):
        path = self._write_payload(["a::0:10", "a::0:10"])

        with self.assertRaisesRegex(ValueError, "duplicate"):
            pace_star_roles.load_clip_filter(str(path))

    def test_none_disables_filtering(self):
        self.assertIsNone(pace_star_roles.load_clip_filter(None))

    def test_good_completion_and_foot_tracking_is_mastered(self):
        role, reasons = pace_star_roles.classify_clip_role(
            completion_rate=0.8,
            completion_threshold=0.8,
            foot_endpoint_error=0.059,
            foot_endpoint_error_threshold=0.06,
        )

        self.assertEqual(role, "mastered")
        self.assertEqual(reasons, [])

    def test_foot_tracking_at_threshold_is_challenging_despite_completion(self):
        role, reasons = pace_star_roles.classify_clip_role(
            completion_rate=1.0,
            completion_threshold=0.8,
            foot_endpoint_error=0.06,
            foot_endpoint_error_threshold=0.06,
        )

        self.assertEqual(role, "challenging")
        self.assertEqual(reasons, ["foot_endpoint_error"])

    def test_all_failed_mastery_gates_are_reported(self):
        role, reasons = pace_star_roles.classify_clip_role(
            completion_rate=0.6,
            completion_threshold=0.8,
            foot_endpoint_error=0.06,
            foot_endpoint_error_threshold=0.06,
        )

        self.assertEqual(role, "challenging")
        self.assertEqual(
            reasons, ["completion_rate", "foot_endpoint_error"]
        )

    def test_root_xy_error_at_threshold_is_challenging(self):
        role, reasons = pace_star_roles.classify_clip_role(
            completion_rate=1.0,
            completion_threshold=0.8,
            foot_endpoint_error=0.04,
            foot_endpoint_error_threshold=0.06,
            root_xy_error=0.05,
            root_xy_error_threshold=0.05,
        )

        self.assertEqual(role, "challenging")
        self.assertEqual(reasons, ["root_xy_error"])

    def test_non_finite_foot_error_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "foot_endpoint_error"):
            pace_star_roles.classify_clip_role(
                completion_rate=1.0,
                completion_threshold=0.8,
                foot_endpoint_error=float("nan"),
                foot_endpoint_error_threshold=0.06,
            )


if __name__ == "__main__":
    unittest.main()
