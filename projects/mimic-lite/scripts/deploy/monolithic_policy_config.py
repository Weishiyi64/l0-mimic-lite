"""Read deployment-critical values from a MimicLite policy export config."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import yaml


def _require_sequence(config: dict, key: str, path: Path) -> list:
    value = config.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{path}: {key!r} must be a YAML list")
    return value


def load_policy_action_scale(
    policy_config_path: Path,
    controller_joint_names: Sequence[str],
) -> list[float]:
    """Load and reorder exported action scales for the controller joint order."""

    path = policy_config_path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Policy export config not found: {path}")

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path}: policy export config must be a YAML mapping")

    policy_joint_names = _require_sequence(config, "policy_joint_names", path)
    raw_action_scale = _require_sequence(config, "action_scale", path)
    if len(policy_joint_names) != len(raw_action_scale):
        raise ValueError(
            f"{path}: policy_joint_names/action_scale length mismatch: "
            f"{len(policy_joint_names)} != {len(raw_action_scale)}"
        )
    if not all(isinstance(name, str) and name for name in policy_joint_names):
        raise ValueError(f"{path}: policy_joint_names must contain non-empty strings")

    duplicates = sorted(
        name for name in set(policy_joint_names) if policy_joint_names.count(name) > 1
    )
    if duplicates:
        raise ValueError(f"{path}: duplicate policy_joint_names: {duplicates}")

    action_scale: list[float] = []
    for index, value in enumerate(raw_action_scale):
        if isinstance(value, bool):
            raise ValueError(
                f"{path}: action_scale[{index}] must be a finite positive number"
            )
        try:
            scale = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{path}: action_scale[{index}] must be a finite positive number"
            ) from error
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                f"{path}: action_scale[{index}] must be a finite positive number"
            )
        action_scale.append(scale)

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

    scale_by_joint = dict(zip(policy_joint_names, action_scale, strict=True))
    return [scale_by_joint[name] for name in expected]
