from pathlib import Path

# ---------------------------------------------------------------------------
# warp compatibility shim.
# mjlab 1.2.0 accesses ``wp.context.runtime`` (top-level), but warp-lang >= 1.13
# moved that module to ``warp._src.context``. Alias it back so mjlab's sim init
# (Simulation._should_use_cuda_graph) works without patching site-packages.
# ---------------------------------------------------------------------------
try:
  import warp as _warp

  if not hasattr(_warp, "context"):
    import warp._src.context as _warp_context

    _warp.context = _warp_context
except Exception:
  pass


SRC_PATH: Path = Path(__file__).parent
