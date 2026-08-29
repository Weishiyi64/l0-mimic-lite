from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


ROLE_MAP_FORMAT_VERSION = 2


def classify_clip_role(
    completion_rate: float,
    completion_threshold: float,
    foot_endpoint_error: float,
    foot_endpoint_error_threshold: float,
    root_xy_error: float | None = None,
    root_xy_error_threshold: float | None = None,
) -> tuple[str, list[str]]:
    """Classify a clip and expose every failed mastery gate."""
    if not math.isfinite(completion_rate) or not 0.0 <= completion_rate <= 1.0:
        raise ValueError("completion_rate must be in [0, 1]")
    if (
        not math.isfinite(completion_threshold)
        or not 0.0 <= completion_threshold <= 1.0
    ):
        raise ValueError("completion_threshold must be in [0, 1]")
    if not math.isfinite(foot_endpoint_error) or foot_endpoint_error < 0.0:
        raise ValueError("foot_endpoint_error must be non-negative")
    if (
        not math.isfinite(foot_endpoint_error_threshold)
        or foot_endpoint_error_threshold <= 0.0
    ):
        raise ValueError("foot_endpoint_error_threshold must be positive")
    if (root_xy_error is None) != (root_xy_error_threshold is None):
        raise ValueError(
            "root_xy_error and root_xy_error_threshold must be configured together"
        )
    if root_xy_error is not None:
        if not math.isfinite(root_xy_error) or root_xy_error < 0.0:
            raise ValueError("root_xy_error must be non-negative")
        assert root_xy_error_threshold is not None
        if (
            not math.isfinite(root_xy_error_threshold)
            or root_xy_error_threshold <= 0.0
        ):
            raise ValueError("root_xy_error_threshold must be positive")

    rejection_reasons = []
    if completion_rate < completion_threshold:
        rejection_reasons.append("completion_rate")
    # The threshold is the start of the challenging region: an error exactly
    # on the configured boundary is not considered mastered.
    if foot_endpoint_error >= foot_endpoint_error_threshold:
        rejection_reasons.append("foot_endpoint_error")
    if (
        root_xy_error is not None
        and root_xy_error_threshold is not None
        and root_xy_error >= root_xy_error_threshold
    ):
        rejection_reasons.append("root_xy_error")
    role = "challenging" if rejection_reasons else "mastered"
    return role, rejection_reasons


def load_clip_filter(path: str | None) -> set[str] | None:
    """Load an optional diagnostic clip list without backend dependencies."""
    if path is None:
        return None
    payload = json.loads(Path(path).expanduser().read_text())
    if isinstance(payload, dict):
        payload = payload.get("clip_ids", payload.get("clips"))
    if not isinstance(payload, list) or not all(
        isinstance(clip_id, str) for clip_id in payload
    ):
        raise ValueError(
            "stratify_clip_filter must contain a JSON string list or a "
            "{'clip_ids': [...]} object"
        )
    if not payload:
        raise ValueError("stratify_clip_filter must not be empty")
    if len(set(payload)) != len(payload):
        raise ValueError("stratify_clip_filter contains duplicate clip IDs")
    return set(payload)


@dataclass(frozen=True)
class MotionClip:
    clip_id: str
    motion_id: int
    motion_path: str
    start_step: int
    end_step: int
    role: str | None = None
    rejection_reasons: tuple[str, ...] = ()

    @property
    def length(self) -> int:
        return self.end_step - self.start_step


def make_clip_id(motion_path: str, start_step: int, end_step: int) -> str:
    return f"{motion_path}::{start_step}:{end_step}"


def reason_balanced_clip_weights(clips: Sequence[MotionClip]) -> list[float]:
    """Give every mastery-rejection reason equal total sampling mass.

    Old role maps do not carry rejection reasons.  They remain valid and fall
    back to uniform clip sampling through the synthetic ``unspecified`` bucket.
    A clip rejected by multiple gates contributes to every matching bucket.
    """
    if not clips:
        raise ValueError("reason-balanced sampling requires at least one clip")
    reasons_by_clip = [
        tuple(dict.fromkeys(clip.rejection_reasons)) or ("unspecified",)
        for clip in clips
    ]
    counts: dict[str, int] = {}
    for reasons in reasons_by_clip:
        for reason in reasons:
            counts[reason] = counts.get(reason, 0) + 1
    weights = [
        sum(1.0 / counts[reason] for reason in reasons)
        for reasons in reasons_by_clip
    ]
    total = sum(weights)
    return [weight / total for weight in weights]


def make_motion_clips(
    motion_paths: Sequence[object],
    motion_lengths: Sequence[int],
    clip_steps: int,
) -> list[MotionClip]:
    if clip_steps <= 0:
        raise ValueError("clip_steps must be positive")
    if len(motion_paths) != len(motion_lengths):
        raise ValueError(
            "motion_paths and motion_lengths must have identical lengths"
        )

    paths = [str(path) for path in motion_paths]
    if len(set(paths)) != len(paths):
        raise ValueError("Dataset contains duplicate motion paths")

    clips = []
    for motion_id, (motion_path, raw_length) in enumerate(
        zip(paths, motion_lengths)
    ):
        motion_length = int(raw_length)
        if motion_length <= 0:
            raise ValueError(
                f"Motion {motion_path!r} has non-positive length {motion_length}"
            )
        for start_step in range(0, motion_length, clip_steps):
            end_step = min(start_step + clip_steps, motion_length)
            clips.append(
                MotionClip(
                    clip_id=make_clip_id(motion_path, start_step, end_step),
                    motion_id=motion_id,
                    motion_path=motion_path,
                    start_step=start_step,
                    end_step=end_step,
                )
            )
    return clips


def validate_role_payload(
    payload: Mapping[str, object],
    motion_paths: Sequence[object],
    motion_lengths: Sequence[int],
) -> list[MotionClip]:
    if payload.get("format_version") != ROLE_MAP_FORMAT_VERSION:
        raise ValueError(
            f"Motion role map format_version must be {ROLE_MAP_FORMAT_VERSION}; "
            "regenerate it with stratify_l0_motions.py"
        )
    raw_clips = payload.get("clips")
    if not isinstance(raw_clips, list) or not raw_clips:
        raise ValueError("Motion role map must contain a non-empty clips list")

    paths = [str(path) for path in motion_paths]
    lengths = [int(length) for length in motion_lengths]
    if len(paths) != len(lengths):
        raise ValueError(
            "motion_paths and motion_lengths must have identical lengths"
        )
    path_to_id = {path: motion_id for motion_id, path in enumerate(paths)}
    if len(path_to_id) != len(paths):
        raise ValueError("Dataset contains duplicate motion paths")

    clips = []
    seen_ids: set[str] = set()
    intervals_by_motion: list[list[tuple[int, int]]] = [
        [] for _ in paths
    ]
    roles = {"mastered": 0, "challenging": 0}
    for index, raw_clip in enumerate(raw_clips):
        if not isinstance(raw_clip, Mapping):
            raise TypeError(f"clips[{index}] must be a mapping")
        motion_path = str(raw_clip.get("motion_path", ""))
        if motion_path not in path_to_id:
            raise ValueError(
                f"clips[{index}] references unknown motion path {motion_path!r}"
            )
        try:
            start_step = int(raw_clip["start_step"])
            end_step = int(raw_clip["end_step"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"clips[{index}] must define integer start_step and end_step"
            ) from exc
        motion_id = path_to_id[motion_path]
        if not 0 <= start_step < end_step <= lengths[motion_id]:
            raise ValueError(
                f"clips[{index}] has invalid range [{start_step}, {end_step}) "
                f"for motion length {lengths[motion_id]}"
            )
        role = raw_clip.get("role")
        if role not in roles:
            raise ValueError(
                f"clips[{index}] role must be 'mastered' or 'challenging'"
            )
        clip_id = str(
            raw_clip.get(
                "clip_id", make_clip_id(motion_path, start_step, end_step)
            )
        )
        expected_id = make_clip_id(motion_path, start_step, end_step)
        if clip_id != expected_id:
            raise ValueError(
                f"clips[{index}] clip_id does not match its path and range"
            )
        if clip_id in seen_ids:
            raise ValueError(f"Duplicate clip_id {clip_id!r}")
        raw_reasons = raw_clip.get("mastery_rejection_reasons", [])
        if not isinstance(raw_reasons, list) or not all(
            isinstance(reason, str) and reason for reason in raw_reasons
        ):
            raise ValueError(
                f"clips[{index}] mastery_rejection_reasons must be a string list"
            )
        rejection_reasons = tuple(dict.fromkeys(raw_reasons))
        if role == "mastered" and rejection_reasons:
            raise ValueError(
                f"clips[{index}] mastered clip cannot have rejection reasons"
            )
        seen_ids.add(clip_id)
        roles[str(role)] += 1
        intervals_by_motion[motion_id].append((start_step, end_step))
        clips.append(
            MotionClip(
                clip_id=clip_id,
                motion_id=motion_id,
                motion_path=motion_path,
                start_step=start_step,
                end_step=end_step,
                role=str(role),
                rejection_reasons=rejection_reasons,
            )
        )

    if not all(roles.values()):
        raise ValueError(
            "Motion role map must contain at least one mastered and one challenging clip"
        )
    for motion_id, intervals in enumerate(intervals_by_motion):
        cursor = 0
        for start_step, end_step in sorted(intervals):
            if start_step != cursor:
                raise ValueError(
                    f"Motion {paths[motion_id]!r} has a role-map gap or overlap at "
                    f"step {cursor}"
                )
            cursor = end_step
        if cursor != lengths[motion_id]:
            raise ValueError(
                f"Motion {paths[motion_id]!r} role map ends at {cursor}, "
                f"expected {lengths[motion_id]}"
            )

    expected_mastered = {clip.clip_id for clip in clips if clip.role == "mastered"}
    expected_challenging = {
        clip.clip_id for clip in clips if clip.role == "challenging"
    }
    for key, expected in (
        ("mastered", expected_mastered),
        ("challenging", expected_challenging),
    ):
        listed = payload.get(key)
        if listed is not None and set(listed) != expected:
            raise ValueError(f"Top-level {key} clip IDs do not match clips entries")
    return clips
