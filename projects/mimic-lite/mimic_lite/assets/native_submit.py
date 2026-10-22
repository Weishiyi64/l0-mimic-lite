"""Build the host-only pybind11 submitter without Ninja, NVCC or Torch JIT.

Only pybind11 headers come from Torch; this extension uses no Torch C++ API.
An OS lock and atomic publication make parallel seed-worker startup safe even
when the process holding the build lock fails or is interrupted.
"""
import fcntl
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile


def _is_library(path):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return stream.read(4) == b"\x7fELF"


def _build_library(output: Path, command: list[str]):
    """Compile under a process lock; never expose a partially linked library."""
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.parent / "build.log"
    with (output.parent / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Every waiter rechecks the actual artifact, rather than treating lock
        # release as proof that the preceding process built successfully.
        if _is_library(output):
            return
        with tempfile.TemporaryDirectory(prefix="link-", dir=output.parent) as staging:
            temporary = Path(staging) / output.name
            invocation = [*command, "-o", str(temporary)]
            print(f"[PD/TN build] {shlex.join(invocation)}", flush=True)
            try:
                with log.open("w") as stream:
                    stream.write(shlex.join(invocation) + "\n")
                    stream.flush()
                    result = subprocess.run(invocation, cwd=output.parent, stdout=stream,
                                            stderr=subprocess.STDOUT, check=False)
            except OSError as error:
                raise RuntimeError(f"Cannot execute C++ compiler: {error}; log: {log}") from error
            if result.returncode or not _is_library(temporary):
                detail = log.read_text(errors="replace")[-6000:]
                raise RuntimeError(f"C++ build failed (exit {result.returncode}; "
                                   f"valid library={_is_library(temporary)}); log: {log}\n{detail}")
            os.replace(temporary, output)


def _import_library(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


@lru_cache(maxsize=1)
def load_submit_extension():
    import torch
    import nvidia.cuda_runtime
    import triton

    if not sys.platform.startswith("linux"):
        raise RuntimeError("PD/TN native submission currently requires Linux")
    source = Path(__file__).resolve().parent / "csrc" / "actuator_submit.cpp"
    runtime = Path(nvidia.cuda_runtime.__file__).parent
    # CUDA wheels keep crt/ headers in Triton's include tree on this host.
    triton_include = Path(triton.__file__).parent / "backends" / "nvidia" / "include"
    includes = list(dict.fromkeys((str(Path(torch.__file__).parent / "include"),
                                  sysconfig.get_path("include"), sysconfig.get_path("platinclude"),
                                  str(runtime / "include"), str(triton_include))))
    for header in (Path(includes[0]) / "pybind11/pybind11.h",
                   Path(sysconfig.get_path("include")) / "Python.h",
                   runtime / "include/cuda_runtime_api.h", triton_include / "crt/host_defines.h"):
        if not header.is_file():
            raise RuntimeError(f"PD/TN build header missing: {header}")
    libraries = sorted((runtime / "lib").glob("libcudart.so*"))
    if not libraries:
        raise RuntimeError(f"CUDA runtime library missing: {runtime / 'lib'}")
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler or shutil.which(compiler[0]) is None:
        raise RuntimeError(f"PD/TN build requires a host C++ compiler; CXX={compiler!r}")
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    # Include the build recipe as well as the C++ source in the key. Failed
    # Torch-JIT caches are ignored without deleting any earlier run's files.
    identity = source.read_bytes() + Path(__file__).read_bytes() + json.dumps({
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "python": sys.implementation.cache_tag, "soabi": sysconfig.get_config_var("SOABI"),
        "compiler": compiler, "abi": abi, "includes": includes, "runtime": str(libraries[0]),
    }, sort_keys=True).encode()
    digest = hashlib.sha256(identity).hexdigest()[:16]
    directory = source.parents[5] / ".cache" / "actuator_submit" / digest
    name = f"mimic_actuator_submit_{digest}"
    output = directory / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    command = [*compiler, "-shared", "-fPIC", "-fvisibility=hidden", "-O3", "-std=c++17", "-pthread",
               f"-D_GLIBCXX_USE_CXX11_ABI={abi}", f"-DMIMIC_ACTUATOR_SUBMIT_MODULE={name}",
               *(f"-I{path}" for path in includes), str(source), str(libraries[0]),
               f"-Wl,-rpath,{runtime / 'lib'}"]
    try:
        _build_library(output, command)
        return _import_library(name, output)
    except Exception as error:
        raise RuntimeError(f"Could not build/load PD/TN submitter: {error}; "
                           f"library: {output}; select task.sim.actuator_submit_mode=groups "
                           "to roll back") from error
