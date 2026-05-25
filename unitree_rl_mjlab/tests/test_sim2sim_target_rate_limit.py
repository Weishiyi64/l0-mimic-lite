"""Checks for optional sim2sim target-position rate limiting."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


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


def test_target_rate_limit_can_be_disabled_from_cli() -> None:
    module = _load_module()
    parser = module._parser()

    default_args = parser.parse_args([])
    unlimited_args = parser.parse_args(["--no-target-rate-limit"])

    assert default_args.target_rate_limit is True
    assert unlimited_args.target_rate_limit is False


def test_actual_joint_velocity_hard_limit_is_opt_in_from_cli() -> None:
    module = _load_module()
    parser = module._parser()

    default_args = parser.parse_args([])
    hard_limited_args = parser.parse_args(["--hard-joint-velocity-limit"])

    assert default_args.hard_joint_velocity_limit is False
    assert hard_limited_args.hard_joint_velocity_limit is True


def test_disabled_target_rate_limit_uses_policy_target_directly() -> None:
    module = _load_module()
    desired = np.array([10.0, -10.0], dtype=np.float64)
    previous = np.array([0.0, 0.0], dtype=np.float64)
    velocity_limits = np.array([1.0, 1.0], dtype=np.float64)

    limited = module._select_target_position(
        desired,
        previous,
        velocity_limits,
        dt=0.02,
        target_rate_limit=True,
    )
    unlimited = module._select_target_position(
        desired,
        previous,
        velocity_limits,
        dt=0.02,
        target_rate_limit=False,
    )

    np.testing.assert_allclose(limited, [0.02, -0.02])
    np.testing.assert_allclose(unlimited, desired)


def test_actual_joint_velocity_hard_limit_clamps_only_actuated_joints() -> None:
    module = _load_module()
    qvel = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, -10.0, 0.5])
    velocity_limits = np.array([3.0, 4.0, 1.0])

    module._apply_joint_velocity_hard_limit(qvel, velocity_limits)

    np.testing.assert_allclose(qvel[:6], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    np.testing.assert_allclose(qvel[6:], [3.0, -4.0, 0.5])
