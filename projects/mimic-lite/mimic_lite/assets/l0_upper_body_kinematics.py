"""Upper-body kinematics loaded from the active L0 MJCF.

The emotion task synthesizes arm and neck targets that are not stored as body
poses in every motion dataset.  Keep those targets tied to the selected robot
description instead of duplicating link offsets from one L0 revision.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class BodyTransform:
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]


@dataclass(frozen=True)
class L0UpperBodyKinematics:
    shoulder_pitch: tuple[BodyTransform, BodyTransform]
    shoulder_roll: tuple[BodyTransform, BodyTransform]
    elbow_roll: tuple[BodyTransform, BodyTransform]
    endpoint_offset: tuple[tuple[float, float, float], tuple[float, float, float]]
    neck_yaw: BodyTransform
    neck_pitch: BodyTransform
    neck_roll: BodyTransform


def l0_asset_mjcf_path(asset) -> str | Path:
    """Return the source MJCF retained by each supported backend asset."""
    path = getattr(asset.cfg, "source_mjcf_path", None)
    if path is None:
        path = getattr(asset.cfg, "mjcf_path", None)
    if path is None:
        raise ValueError("L0 asset configuration does not expose its source MJCF path")
    return path


def _numbers(element: ET.Element, key: str, default: str) -> tuple[float, ...]:
    return tuple(float(value) for value in element.get(key, default).split())


def _transform(body: ET.Element) -> BodyTransform:
    pos = _numbers(body, "pos", "0 0 0")
    quat = _numbers(body, "quat", "1 0 0 0")
    if len(pos) != 3 or len(quat) != 4:
        raise ValueError(f"Invalid body transform for {body.get('name')!r}")
    return BodyTransform(pos=pos, quat=quat)


def _child_body(parent: ET.Element, name: str) -> ET.Element:
    for body in parent.findall("body"):
        if body.get("name") == name:
            return body
    raise ValueError(f"MJCF body {name!r} is not a direct child of {parent.get('name')!r}")


def _joint_axis(body: ET.Element, name: str) -> tuple[float, float, float]:
    for joint in body.findall("joint"):
        if joint.get("name") == name:
            axis = _numbers(joint, "axis", "0 0 1")
            if len(axis) != 3:
                break
            return axis
    raise ValueError(f"MJCF joint {name!r} is not attached to {body.get('name')!r}")


def _endpoint_offset(elbow: ET.Element, side: str) -> tuple[float, float, float]:
    expected = f"{side}_elbow_roll_link_collision"
    for geom in elbow.findall("geom"):
        if geom.get("name") == expected:
            pos = _numbers(geom, "pos", "0 0 0")
            if len(pos) == 3:
                return pos
    raise ValueError(f"MJCF geom {expected!r} is required for the hand endpoint")


@lru_cache(maxsize=None)
def load_l0_upper_body_kinematics(
    mjcf_path: str | Path,
) -> L0UpperBodyKinematics:
    """Load and validate the L0 arm/neck chains from ``mjcf_path``."""

    path = Path(mjcf_path).expanduser().resolve()
    root = ET.parse(path).getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"{path}: MJCF has no worldbody")
    base = next(
        (body for body in worldbody.findall("body") if body.get("name") == "base_link"),
        None,
    )
    if base is None:
        raise ValueError(f"{path}: MJCF has no base_link body")

    shoulder_pitch = []
    shoulder_roll = []
    elbow_roll = []
    endpoint_offset = []
    for side in ("left", "right"):
        pitch = _child_body(base, f"{side}_shoulder_pitch_link")
        roll = _child_body(pitch, f"{side}_shoulder_roll_link")
        elbow = _child_body(roll, f"{side}_elbow_roll_link")
        expected_axes = (
            (_joint_axis(pitch, f"{side}_shoulder_pitch_joint"), (0.0, 1.0, 0.0)),
            (_joint_axis(roll, f"{side}_shoulder_roll_joint"), (1.0, 0.0, 0.0)),
            (_joint_axis(elbow, f"{side}_elbow_roll_joint"), (1.0, 0.0, 0.0)),
        )
        for actual, expected in expected_axes:
            if actual != expected:
                raise ValueError(
                    f"{path}: unsupported {side} arm joint axis {actual}; expected {expected}"
                )
        shoulder_pitch.append(_transform(pitch))
        shoulder_roll.append(_transform(roll))
        elbow_roll.append(_transform(elbow))
        endpoint_offset.append(_endpoint_offset(elbow, side))

    neck_yaw = _child_body(base, "neck_yaw_link")
    neck_pitch = _child_body(neck_yaw, "neck_pitch_link")
    neck_roll = _child_body(neck_pitch, "neck_roll_link")
    expected_neck_axes = (
        (_joint_axis(neck_yaw, "neck_yaw_joint"), (0.0, 0.0, 1.0)),
        (_joint_axis(neck_pitch, "neck_pitch_joint"), (0.0, 1.0, 0.0)),
        (_joint_axis(neck_roll, "neck_roll_joint"), (1.0, 0.0, 0.0)),
    )
    for actual, expected in expected_neck_axes:
        if actual != expected:
            raise ValueError(
                f"{path}: unsupported neck joint axis {actual}; expected {expected}"
            )

    return L0UpperBodyKinematics(
        shoulder_pitch=tuple(shoulder_pitch),
        shoulder_roll=tuple(shoulder_roll),
        elbow_roll=tuple(elbow_roll),
        endpoint_offset=tuple(endpoint_offset),
        neck_yaw=_transform(neck_yaw),
        neck_pitch=_transform(neck_pitch),
        neck_roll=_transform(neck_roll),
    )
