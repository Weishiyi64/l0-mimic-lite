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


if __name__ == "__main__":
    unittest.main()
