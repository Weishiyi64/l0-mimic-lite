"""Checks for optional heatmap output in the MuJoCo sim2sim runner."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


def _load_module():
    module_path = Path("scripts/sim2sim_l0_v2.py")
    assert module_path.exists()
    spec = importlib.util.spec_from_file_location("sim2sim_l0_v2", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_heatmap_output_is_opt_in_from_cli() -> None:
    module = _load_module()
    parser = module._parser()

    default_args = parser.parse_args([])
    heatmap_args = parser.parse_args([
        "--plot-heatmap",
        "--heatmap-output-dir",
        "figures/custom_heatmaps",
        "--heatmap-prefix",
        "unlimited",
    ])

    assert default_args.plot_heatmap is False
    assert default_args.heatmap_output_dir == Path("figures/sim2sim_heatmaps")
    assert default_args.heatmap_prefix == "sim2sim"
    assert heatmap_args.plot_heatmap is True
    assert heatmap_args.heatmap_output_dir == Path("figures/custom_heatmaps")
    assert heatmap_args.heatmap_prefix == "unlimited"


def test_heatmap_logs_are_allocated_only_when_enabled() -> None:
    module = _load_module()

    disabled = module._create_heatmap_logs(enabled=False, max_steps=3)
    enabled = module._create_heatmap_logs(enabled=True, max_steps=3)

    assert disabled is None
    assert enabled is not None
    assert enabled.torques.shape == (3, module.NUM_ACTIONS)
    assert enabled.velocities.shape == (3, module.NUM_ACTIONS)


def test_heatmap_plot_uses_tn_envelope_when_tn_limits_are_enabled(tmp_path) -> None:
    module = _load_module()
    calls = []

    fake_plot_module = types.ModuleType("plot_sim2sim_heatmap")

    def fake_plot_joint_heatmaps(*args, **kwargs):
        calls.append((args, kwargs))

    fake_plot_module.plot_joint_heatmaps = fake_plot_joint_heatmaps
    original = sys.modules.get("plot_sim2sim_heatmap")
    sys.modules["plot_sim2sim_heatmap"] = fake_plot_module
    try:
        logs = module._create_heatmap_logs(enabled=True, max_steps=1)
        assert logs is not None
        module._plot_heatmap_logs(
            logs,
            1,
            tmp_path,
            "tn_case",
            use_tn_limits=True,
        )
    finally:
        if original is None:
            sys.modules.pop("plot_sim2sim_heatmap", None)
        else:
            sys.modules["plot_sim2sim_heatmap"] = original

    assert len(calls) == 1
    assert calls[0][1]["envelope"] == "tn"


def test_heatmap_plot_uses_constant_envelope_without_tn_limits(tmp_path) -> None:
    module = _load_module()
    calls = []

    fake_plot_module = types.ModuleType("plot_sim2sim_heatmap")

    def fake_plot_joint_heatmaps(*args, **kwargs):
        calls.append((args, kwargs))

    fake_plot_module.plot_joint_heatmaps = fake_plot_joint_heatmaps
    original = sys.modules.get("plot_sim2sim_heatmap")
    sys.modules["plot_sim2sim_heatmap"] = fake_plot_module
    try:
        logs = module._create_heatmap_logs(enabled=True, max_steps=1)
        assert logs is not None
        module._plot_heatmap_logs(
            logs,
            1,
            tmp_path,
            "constant_case",
            use_tn_limits=False,
        )
    finally:
        if original is None:
            sys.modules.pop("plot_sim2sim_heatmap", None)
        else:
            sys.modules["plot_sim2sim_heatmap"] = original

    assert len(calls) == 1
    assert calls[0][1]["envelope"] == "constant"
