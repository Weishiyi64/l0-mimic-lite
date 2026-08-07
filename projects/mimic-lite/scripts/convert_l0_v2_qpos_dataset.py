"""Convert compact L0_V2 reference motions into an Any4HDMI qpos dataset."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_roll_joint",
    "neck_yaw_joint", "neck_pitch_joint", "neck_roll_joint",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mjcf", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    mjcf = args.mjcf.expanduser().resolve()
    source_files = sorted(source.glob("*.npz"))
    if not source_files:
        raise FileNotFoundError(f"No NPZ motions found in {source}")
    if not mjcf.is_file():
        raise FileNotFoundError(f"MJCF not found: {mjcf}")
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists: {output}; pass --overwrite")
        shutil.rmtree(output)
    motions_dir = output / "motions"
    motions_dir.mkdir(parents=True)

    total_frames = 0
    total_seconds = 0.0
    fps_values: list[float] = []
    for source_path in source_files:
        with np.load(source_path, allow_pickle=False) as data:
            joint_pos = np.asarray(data["joint_pos"], dtype=np.float32)
            root_pos = np.asarray(data["root_pos"], dtype=np.float32)
            root_quat = np.asarray(data["root_quat_w"], dtype=np.float32)
            fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        frames = joint_pos.shape[0]
        if joint_pos.shape != (frames, len(JOINT_NAMES)):
            raise ValueError(f"Invalid joint_pos shape in {source_path}: {joint_pos.shape}")
        if root_pos.shape != (frames, 3) or root_quat.shape != (frames, 4):
            raise ValueError(f"Invalid root pose shape in {source_path}")
        quat_norm = np.linalg.norm(root_quat, axis=-1, keepdims=True)
        if np.any(quat_norm < 1.0e-8):
            raise ValueError(f"Zero root quaternion in {source_path}")
        root_quat = root_quat / quat_norm
        qpos = np.concatenate((root_pos, root_quat, joint_pos), axis=-1)
        np.savez_compressed(motions_dir / source_path.name, qpos=qpos.astype(np.float32))
        total_frames += frames
        total_seconds += max(frames - 1, 0) / fps
        fps_values.append(fps)

    qpos_names = [
        "root_x", "root_y", "root_z", "root_qw", "root_qx", "root_qy", "root_qz",
        *JOINT_NAMES,
    ]
    timestep = total_seconds / max(total_frames - len(source_files), 1)
    manifest = {
        "format_version": 2,
        "dataset_name": source.name,
        "mjcf": str(mjcf),
        "motions_subdir": "motions",
        "timestep": timestep,
        "qpos_dim": len(qpos_names),
        "qpos_names": qpos_names,
        "num_motions": len(source_files),
        "total_hours": total_seconds / 3600.0,
        "source": {
            "path": str(source),
            "format": "root_pos+root_quat_w+joint_pos",
            "quaternion_convention": "wxyz",
            "fps_min": min(fps_values),
            "fps_max": max(fps_values),
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Converted {len(source_files)} motions, {total_frames} frames -> {output}")


if __name__ == "__main__":
    main()
