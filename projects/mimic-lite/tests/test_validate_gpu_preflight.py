"""CPU tests for validation GPU admission; no CUDA processes are launched."""

import os
import json
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/validate_pretrained_finetune.sh"
SOURCE = SCRIPT.read_text()
START = SOURCE.index("check_gpu() {\n")
GPU_CHECK = SOURCE[START:SOURCE.index("\n}\n", START) + 3]
START = SOURCE.index("for run in evaluation play_base ")
OUTPUT_CHECK = SOURCE[START:SOURCE.index("\ndone\n", START) + 6]


class ValidationGpuPreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        nvidia_smi = self.root / "nvidia-smi"
        nvidia_smi.write_text("""#!/usr/bin/env bash
set -eu
case "$*" in
  *--query-gpu=uuid*)
    [[ "${FAIL_QUERY:-}" != uuid ]] || exit 1
    printf '%s\\n' "${MOCK_UUID:-GPU-test}"
    ;;
  *--query-gpu=memory.free*)
    [[ "${FAIL_QUERY:-}" != memory ]] || exit 1
    printf '%s\\n' "${MOCK_FREE_MB:-8192}"
    ;;
  "")
    [[ "${FAIL_QUERY:-}" != display ]] || exit 1
    echo 'GPU 0: C existing-training 3278 MiB'
    ;;
  *) echo "Unexpected NVIDIA query: $*" >&2; exit 1 ;;
esac
""")
        nvidia_smi.chmod(0o755)

    def run_check(self, **settings):
        env = dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}",
                   CUDA_VISIBLE_DEVICES="0", MIN_FREE_GPU_MB="4096")
        env.update(settings)
        return subprocess.run(["bash", "-c", f"set -euo pipefail\n{GPU_CHECK}\ncheck_gpu"],
                              env=env, text=True, capture_output=True)

    def test_busy_gpu_with_sufficient_memory_is_allowed(self):
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("existing-training", result.stdout)
        self.assertIn("validation may share", result.stdout)

    def test_memory_threshold_boundary(self):
        for free, expected in [(4095, 1), (4096, 0)]:
            with self.subTest(free=free):
                result = self.run_check(MOCK_FREE_MB=str(free))
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_custom_threshold_and_uuid_selection(self):
        result = self.run_check(CUDA_VISIBLE_DEVICES="GPU-test", MIN_FREE_GPU_MB="6144",
                                MOCK_FREE_MB="5000")
        self.assertEqual(result.returncode, 1)
        self.assertIn("GPU GPU-test has 5000 MiB free", result.stderr)
        self.assertIn("requires 6144 MiB", result.stderr)

    def test_query_errors_stop_launch(self):
        for query in ["display", "uuid", "memory"]:
            with self.subTest(query=query):
                self.assertNotEqual(self.run_check(FAIL_QUERY=query).returncode, 0)

    def test_multiple_gpu_rows_are_rejected(self):
        result = self.run_check(MOCK_UUID="GPU-test\nGPU-other")
        self.assertEqual(result.returncode, 1)
        self.assertIn("one physical GPU", result.stderr)

    def test_unavailable_memory_is_rejected(self):
        result = self.run_check(MOCK_FREE_MB="[N/A]")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Cannot read free GPU memory", result.stderr)

    def test_memory_whitespace_is_accepted(self):
        self.assertEqual(self.run_check(MOCK_FREE_MB=" 8192 ").returncode, 0)

    def test_cli_overrides_environment_and_rejects_invalid_thresholds(self):
        result = subprocess.run(["bash", str(SCRIPT), "--min-free-gpu-mb", "6144",
                                 "--print-config"], text=True, capture_output=True,
                                env=dict(os.environ, MIN_FREE_GPU_MB="2048"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("MIN_FREE_GPU_MB=6144", result.stdout)
        for value in ["0", "-1", "1.5", "abc"]:
            with self.subTest(value=value):
                result = subprocess.run(["bash", str(SCRIPT), "--min-free-gpu-mb", value,
                                         "--print-config"], text=True, capture_output=True)
                self.assertEqual(result.returncode, 2)

    def test_empty_evaluation_can_be_retried_but_outputs_are_preserved(self):
        evaluation = self.root / "evaluation"
        evaluation.mkdir()
        def check_outputs():
            return subprocess.run(["bash", "-c", f"set -euo pipefail\n{OUTPUT_CHECK}"],
                                  env=dict(os.environ, EXP=str(self.root)),
                                  text=True, capture_output=True)
        self.assertEqual(check_outputs().returncode, 0)
        result_file = evaluation / "base_summary.json"
        result_file.write_text("{}")
        self.assertEqual(check_outputs().returncode, 1)
        self.assertEqual(result_file.read_text(), "{}")
        result_file.unlink()
        (evaluation / ".hidden-result").touch()
        self.assertEqual(check_outputs().returncode, 1)

    def test_prepared_task_overrides_stale_shell_task(self):
        (self.root / "preparation.json").write_text(json.dumps({"task": "tracking-act-0003-l0"}))
        start = SOURCE.index('TASK=$(python - "$CFG/preparation.json"')
        end = SOURCE.index('\nMOTION_NPZ=', start)
        result = subprocess.run(["bash", "-c", f"set -euo pipefail\n{SOURCE[start:end]}"],
                                env=dict(os.environ, CFG=str(self.root),
                                         TASK="tracking-act-0002-l0"),
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Validation task (prepared): tracking-act-0003-l0", result.stdout)


if __name__ == "__main__":
    unittest.main()
