"""Read deployment-critical values from a MimicLite policy export config."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class PolicyDeployConfig:
    """Deployment values resolved in the controller's explicit joint order."""

    action_scale: list[float]
    joint_kp: list[float]
    joint_kd: list[float]
    default_joint_pos: list[float]


def _require_sequence(config: dict, key: str, path: Path) -> list:
    value = config.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{path}: {key!r} must be a YAML list")
    return value


def _load_policy_config(policy_config_path: Path) -> tuple[Path, dict]:
    path = policy_config_path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Policy export config not found: {path}")

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path}: policy export config must be a YAML mapping")
    return path, config


def _validate_joint_order(
    config: dict, path: Path, controller_joint_names: Sequence[str]
) -> tuple[list[str], list[str]]:
    policy_joint_names = _require_sequence(config, "policy_joint_names", path)
    if not all(isinstance(name, str) and name for name in policy_joint_names):
        raise ValueError(f"{path}: policy_joint_names must contain non-empty strings")
    duplicates = sorted(
        name for name in set(policy_joint_names) if policy_joint_names.count(name) > 1
    )
    if duplicates:
        raise ValueError(f"{path}: duplicate policy_joint_names: {duplicates}")

    expected = list(controller_joint_names)
    if len(expected) != len(set(expected)):
        raise ValueError("Controller joint order contains duplicate names")
    missing = sorted(set(expected) - set(policy_joint_names))
    extra = sorted(set(policy_joint_names) - set(expected))
    if missing or extra:
        raise ValueError(
            f"{path}: policy/controller joint set mismatch; "
            f"missing={missing}, extra={extra}"
        )
    return policy_joint_names, expected


def _finite_number(value: object, description: str, path: Path) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{path}: {description} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: {description} must be a finite number") from error
    if not math.isfinite(number):
        raise ValueError(f"{path}: {description} must be a finite number")
    return number


def _resolve_pattern_values(
    config: dict,
    key: str,
    joint_names: Sequence[str],
    path: Path,
    *,
    nonnegative: bool,
) -> list[float]:
    patterns = config.get(key)
    if not isinstance(patterns, dict) or not patterns:
        raise ValueError(f"{path}: {key!r} must be a non-empty YAML mapping")
    compiled = []
    for pattern, raw_value in patterns.items():
        if not isinstance(pattern, str) or not pattern:
            raise ValueError(f"{path}: {key} patterns must be non-empty strings")
        try:
            regex = re.compile(pattern)
        except re.error as error:
            raise ValueError(f"{path}: invalid {key} pattern {pattern!r}: {error}") from error
        value = _finite_number(raw_value, f"{key}[{pattern!r}]", path)
        if nonnegative and value < 0.0:
            raise ValueError(f"{path}: {key}[{pattern!r}] must be nonnegative")
        compiled.append((pattern, regex, value))

    resolved = []
    for joint_name in joint_names:
        matches = [(pattern, value) for pattern, regex, value in compiled if regex.fullmatch(joint_name)]
        if len(matches) != 1:
            matched_patterns = [pattern for pattern, _ in matches]
            raise ValueError(
                f"{path}: {key} must match joint {joint_name!r} exactly once; "
                f"matched={matched_patterns}"
            )
        resolved.append(matches[0][1])
    return resolved


def _resolve_action_scale(
    config: dict,
    path: Path,
    policy_joint_names: Sequence[str],
    target_joint_names: Sequence[str],
) -> list[float]:
    raw_values = _require_sequence(config, "action_scale", path)
    if len(policy_joint_names) != len(raw_values):
        raise ValueError(
            f"{path}: policy_joint_names/action_scale length mismatch: "
            f"{len(policy_joint_names)} != {len(raw_values)}"
        )
    values = []
    for index, value in enumerate(raw_values):
        try:
            scale = _finite_number(value, f"action_scale[{index}]", path)
        except ValueError as error:
            raise ValueError(
                f"{path}: action_scale[{index}] must be a finite positive number"
            ) from error
        if scale <= 0.0:
            raise ValueError(
                f"{path}: action_scale[{index}] must be a finite positive number"
            )
        values.append(scale)
    value_by_joint = dict(zip(policy_joint_names, values, strict=True))
    return [value_by_joint[name] for name in target_joint_names]


def load_policy_deploy_config(
    policy_config_path: Path,
    controller_joint_names: Sequence[str],
) -> PolicyDeployConfig:
    """Load all controller-critical values from a native policy export."""

    path, config = _load_policy_config(policy_config_path)
    policy_joint_names, expected = _validate_joint_order(
        config, path, controller_joint_names
    )

    return PolicyDeployConfig(
        action_scale=_resolve_action_scale(
            config, path, policy_joint_names, expected
        ),
        joint_kp=_resolve_pattern_values(
            config, "joint_kp", expected, path, nonnegative=True
        ),
        joint_kd=_resolve_pattern_values(
            config, "joint_kd", expected, path, nonnegative=True
        ),
        default_joint_pos=_resolve_pattern_values(
            config, "default_joint_pos", expected, path, nonnegative=False
        ),
    )


def load_policy_action_scale(
    policy_config_path: Path,
    controller_joint_names: Sequence[str],
) -> list[float]:
    """Load action scales while retaining compatibility with existing callers."""

    path, config = _load_policy_config(policy_config_path)
    policy_joint_names, expected = _validate_joint_order(
        config, path, controller_joint_names
    )
    return _resolve_action_scale(config, path, policy_joint_names, expected)
