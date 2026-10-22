#!/usr/bin/env python3
"""Build the host-only PD/TN submitter; does not launch a CUDA workload."""
import importlib.util
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT.parents[1])]

if __name__ == "__main__":
    # Import the builder without importing tasks/assets or initializing a backend.
    spec = importlib.util.spec_from_file_location(
        "native_submit_builder", PROJECT / "mimic_lite/assets/native_submit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(module.load_submit_extension().__file__)
