#!/usr/bin/env python3
"""Smooth an L0 motion to its existing final pose and append a static hold."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np


VERSION = "l0_terminal_quintic_hold_v1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quintic_time_warp(progress: float, initial_slope: float) -> float:
    """Warp from 0 to 1 with selected initial slope and zero final slope/acceleration."""
    c1 = initial_slope
    matrix = np.array([[1.0, 1.0, 1.0], [3.0, 4.0, 5.0], [6.0, 12.0, 20.0]])
    c3, c4, c5 = np.linalg.solve(matrix, np.array([1.0 - c1, -c1, 0.0]))
    return c1 * progress + c3 * progress**3 + c4 * progress**4 + c5 * progress**5


def interpolate_qpos(model: mujoco.MjModel, qpos: np.ndarray,
                     fractional_index: float) -> np.ndarray:
    lower = int(np.floor(fractional_index))
    upper = min(lower + 1, len(qpos) - 1)
    fraction = fractional_index - lower
    if upper == lower or fraction == 0.0:
        return qpos[lower].copy()
    tangent = np.empty(model.nv, dtype=np.float64)
    mujoco.mj_differentiatePos(model, tangent, 1.0, qpos[lower], qpos[upper])
    result = qpos[lower].copy()
    mujoco.mj_integratePos(model, result, tangent, fraction)
    return result


def recompute_velocity(model: mujoco.MjModel, qpos: np.ndarray, dt: float,
                       start: int, preserved: np.ndarray) -> np.ndarray:
    qvel = np.zeros((len(qpos), model.nv), dtype=np.float64)
    qvel[:start + 1] = preserved[:start + 1]
    for index in range(start + 1, len(qpos)):
        before = max(start, index - 1)
        after = min(len(qpos) - 1, index + 1)
        if before == after:
            continue
        mujoco.mj_differentiatePos(
            model, qvel[index], (after - before) * dt, qpos[before], qpos[after]
        )
    return qvel.astype(np.float32)


def smooth(path: Path, output: Path, model_path: Path, source_tail_seconds: float,
           decel_seconds: float, hold_seconds: float) -> dict:
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model_hash = sha256(model_path)
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key].copy() for key in loaded.files}
    recorded_hash = str(np.asarray(arrays["model_xml_sha256"]).item())
    if recorded_hash != model_hash:
        raise ValueError(f"{path}: NPZ model hash does not match {model_path}")
    qpos = arrays["qpos"].astype(np.float64)
    old_qvel = arrays["qvel"].astype(np.float64)
    fps = float(np.asarray(arrays["fps"]).item())
    if qpos.shape[1] != model.nq or old_qvel.shape != (len(qpos), model.nv):
        raise ValueError(f"{path}: qpos/qvel shape does not match the V5 model")
    if not np.isfinite(qpos).all() or not np.isfinite(old_qvel).all():
        raise ValueError(f"{path}: non-finite qpos/qvel")
    dt = 1.0 / fps
    source_intervals = round(source_tail_seconds * fps)
    decel_intervals = round(decel_seconds * fps)
    hold_intervals = round(hold_seconds * fps)
    if source_intervals < 2 or decel_intervals < source_intervals or hold_intervals < 1:
        raise ValueError("deceleration requires >=2 intervals and hold requires >=1 interval")
    if source_intervals >= len(qpos) - 1:
        raise ValueError("source tail is too long for this motion")
    start = len(qpos) - 1 - source_intervals
    duration = decel_intervals * dt

    transition = np.empty((decel_intervals + 1, model.nq), dtype=np.float64)
    transition[0] = qpos[start]
    initial_slope = decel_intervals / source_intervals
    for offset in range(1, decel_intervals):
        progress = offset / decel_intervals
        source_index = start + quintic_time_warp(progress, initial_slope) * source_intervals
        transition[offset] = interpolate_qpos(model, qpos, source_index)
    # Preserve both splice and requested final pose bit-for-bit.
    transition[-1] = qpos[-1]
    smoothed = np.concatenate([qpos[:start], transition])
    extended = np.concatenate([
        smoothed,
        np.repeat(qpos[-1][None, :], hold_intervals, axis=0),
    ])
    qvel = recompute_velocity(model, extended, dt, start, old_qvel)
    terminal_frame = len(smoothed) - 1
    qvel[terminal_frame:] = 0.0

    arrays["qpos"] = extended.astype(np.float32)
    arrays["qvel"] = qvel
    arrays["root_pos"] = arrays["qpos"][:, :3]
    arrays["root_quat_w"] = arrays["qpos"][:, 3:7]
    arrays["root_quat"] = arrays["qpos"][:, 3:7]
    arrays["joint_pos"] = arrays["qpos"][:, 7:]
    arrays["joint_vel"] = arrays["qvel"][:, 6:]
    arrays["time_s"] = np.arange(len(extended), dtype=np.float64) * dt
    arrays["terminal_smoothing_version"] = np.array([VERSION])
    arrays["terminal_smoothing_source_npz_sha256"] = np.array([sha256(path)])
    arrays["terminal_decel_seconds"] = np.array([duration])
    arrays["terminal_hold_seconds"] = np.array([hold_intervals * dt])
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    np.savez_compressed(output, **arrays)

    report = {
        "version": VERSION,
        "source": str(path.resolve()),
        "source_npz_sha256": sha256(path),
        "output": str(output.resolve()),
        "output_npz_sha256": sha256(output),
        "model_xml_sha256": model_hash,
        "fps": fps,
        "source_frames": len(qpos),
        "output_frames": len(extended),
        "decel_start_frame": start,
        "source_tail_intervals": source_intervals,
        "source_tail_seconds": source_intervals * dt,
        "decel_intervals": decel_intervals,
        "decel_seconds": duration,
        "hold_intervals": hold_intervals,
        "hold_seconds": hold_intervals * dt,
        "prefix_qpos_preserved": bool(np.array_equal(arrays["qpos"][:start + 1], qpos[:start + 1])),
        "final_pose_preserved": bool(np.array_equal(arrays["qpos"][-1], qpos[-1])),
        "final_qvel_max_abs": float(np.max(np.abs(arrays["qvel"][-1]))),
    }
    report_path = output.with_suffix(".terminal_smoothing.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source-tail-seconds", type=float, default=0.5)
    parser.add_argument("--decel-seconds", type=float, default=1.0)
    parser.add_argument("--hold-seconds", type=float, default=1.0)
    args = parser.parse_args()
    if args.source_tail_seconds <= 0 or args.decel_seconds <= 0 or args.hold_seconds <= 0:
        parser.error("durations must be positive")
    smooth(
        args.input.expanduser().resolve(), args.output.expanduser().resolve(),
        args.model.expanduser().resolve(), args.source_tail_seconds,
        args.decel_seconds, args.hold_seconds,
    )


if __name__ == "__main__":
    main()
