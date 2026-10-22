"""User-run CPU regressions for failed and concurrent native builds.

The fake compiler writes inert ELF-marked bytes; these tests never compile C++,
import a native library, initialize Torch, or launch a GPU workload.
"""
import importlib.util
import multiprocessing
from pathlib import Path
import sys
import tempfile
import unittest


LOADER_PATH = Path(__file__).resolve().parents[1] / "mimic_lite/assets/native_submit.py"


def load_builder():
    spec = importlib.util.spec_from_file_location("native_submit_test_builder", LOADER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def competing_build(output, compiler, gate, queue):
    gate.wait(10)
    try:
        load_builder()._build_library(Path(output), [sys.executable, compiler])
        queue.put(None)
    except Exception as error:
        queue.put(str(error))


class NativeSubmitLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="native submit ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "cache/submit.so"
        self.builder = load_builder()

    def compiler(self, content, filename="compiler.py"):
        path = self.root / filename
        path.write_text("from pathlib import Path\nimport sys\n" + content)
        return path

    def test_failed_link_is_not_published_and_next_build_can_recover(self):
        broken = self.compiler(
            "Path(sys.argv[-1]).write_bytes(b'\\x7fELFpartial')\n"
            "print('deliberate link failure', file=sys.stderr)\n"
            "sys.exit(2)\n", "broken.py")
        with self.assertRaisesRegex(RuntimeError, "deliberate link failure"):
            self.builder._build_library(self.output, [sys.executable, str(broken)])
        self.assertFalse(self.output.exists())
        self.assertIn("deliberate link failure", (self.output.parent / "build.log").read_text())
        fixed = self.compiler("Path(sys.argv[-1]).write_bytes(b'\\x7fELFcomplete')\n")
        self.builder._build_library(self.output, [sys.executable, str(fixed)])
        self.assertEqual(self.output.read_bytes(), b"\x7fELFcomplete")
        # The second worker must reuse a complete artifact, even if its compiler
        # command would fail. It must not overwrite an already published library.
        self.builder._build_library(self.output, [sys.executable, str(broken)])
        self.assertEqual(self.output.read_bytes(), b"\x7fELFcomplete")

    def test_success_exit_without_complete_artifact_does_not_publish(self):
        for content in ("pass\n", "Path(sys.argv[-1]).write_bytes(b'')\n"):
            with self.subTest(content=content):
                compiler = self.compiler(content)
                with self.assertRaisesRegex(RuntimeError, "valid library=False"):
                    self.builder._build_library(self.output, [sys.executable, str(compiler)])
                self.assertFalse(self.output.exists())

    def test_three_processes_compile_once_without_importing_missing_artifacts(self):
        counter = self.root / "compiler_calls.txt"
        compiler = self.compiler(
            f"with Path({str(counter)!r}).open('a') as stream: stream.write('build\\n')\n"
            "Path(sys.argv[-1]).write_bytes(b'\\x7fELFcomplete')\n")
        context = multiprocessing.get_context("spawn")
        gate, queue = context.Event(), context.Queue()
        processes = [context.Process(target=competing_build,
                                     args=(str(self.output), str(compiler), gate, queue))
                     for _ in range(3)]
        try:
            for process in processes:
                process.start()
            gate.set()
            for process in processes:
                process.join(20)
                self.assertFalse(process.is_alive(), "Build lock did not release")
                self.assertEqual(process.exitcode, 0)
            self.assertEqual([queue.get(timeout=2) for _ in processes], [None] * 3)
            self.assertEqual(counter.read_text().splitlines(), ["build"])
            self.assertEqual(self.output.read_bytes(), b"\x7fELFcomplete")
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join(2)
            queue.close()
            queue.join_thread()


if __name__ == "__main__":
    unittest.main()
