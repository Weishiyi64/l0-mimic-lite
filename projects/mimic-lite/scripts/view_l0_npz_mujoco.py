#!/usr/bin/env python3
"""Validate and replay L0 V5 motion NPZ files in the MuJoCo viewer."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = ROOT / "l0_v5_description/mjcf/l0.xml"
DEFAULT_DATASET = ROOT / "dataset/new emotions"
KNEE_NAMES = ("left_knee_joint", "right_knee_joint")
EXPECTED_KNEE_LIMIT_RAD = np.deg2rad(135.0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def joint_qpos_addresses(model: mujoco.MjModel) -> tuple[list[str], np.ndarray]:
    names, addresses = [], []
    for joint_id in range(model.njnt):
        if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        names.append(name)
        addresses.append(model.jnt_qposadr[joint_id])
    if len(names) != 21 or len(set(names)) != 21:
        raise ValueError(f"Expected 21 unique L0 hinge joints, got {len(names)}")
    return names, np.asarray(addresses, dtype=np.int64)


def free_joint_qpos_address(model: mujoco.MjModel) -> int:
    free_joints = [
        joint_id for joint_id in range(model.njnt)
        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE
    ]
    if len(free_joints) != 1:
        raise ValueError(f"Expected one floating-base free joint, got {len(free_joints)}")
    return int(model.jnt_qposadr[free_joints[0]])


def validate_model(model: mujoco.MjModel) -> dict[str, list[float]]:
    if model.nq != 28 or model.nv != 27:
        raise ValueError(f"Expected L0 V5 nq=28/nv=27, got nq={model.nq}/nv={model.nv}")
    ranges = {}
    for name in KNEE_NAMES:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"Missing knee joint: {name}")
        joint_range = model.jnt_range[joint_id].copy()
        if not np.allclose(joint_range, [0.0, EXPECTED_KNEE_LIMIT_RAD], atol=1e-8):
            raise ValueError(
                f"{name} must have range [0, 135 deg], got "
                f"{np.rad2deg(joint_range).tolist()} deg"
            )
        ranges[name] = np.rad2deg(joint_range).tolist()
    return ranges


def discover_motions(dataset_root: Path, requested: list[str]) -> list[Path]:
    motions = sorted(dataset_root.glob("*/*.npz"))
    if requested:
        wanted = set(requested)
        motions = [path for path in motions if path.stem in wanted]
        found = {path.stem for path in motions}
        if found != wanted:
            raise ValueError(f"Unknown motion names: {sorted(wanted - found)}")
    if not motions:
        raise ValueError(f"No motion NPZ files found under {dataset_root}")
    return motions


def load_motion(path: Path, model_hash: str, model_joint_names: list[str]) -> dict:
    with np.load(path, allow_pickle=False) as loaded:
        required = {"qpos", "fps", "joint_names", "model_xml_sha256"}
        missing = required - set(loaded.files)
        if missing:
            raise ValueError(f"{path}: missing fields {sorted(missing)}")
        qpos = loaded["qpos"].copy()
        fps = float(np.asarray(loaded["fps"]).item())
        names = loaded["joint_names"].tolist()
        recorded_hash = str(np.asarray(loaded["model_xml_sha256"]).item())
    if recorded_hash != model_hash:
        raise ValueError(
            f"{path}: model hash {recorded_hash} does not match current V5 {model_hash}"
        )
    if qpos.ndim != 2 or qpos.shape[1] != 28 or len(qpos) < 2:
        raise ValueError(f"{path}: expected qpos[T,28] with at least two frames")
    if len(names) != 21 or len(set(names)) != 21 or set(names) != set(model_joint_names):
        raise ValueError(f"{path}: joint names do not match the 21-joint V5 model")
    if not np.isfinite(qpos).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"{path}: non-finite motion or invalid FPS")
    np.testing.assert_allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1.0, atol=1e-6)
    source_columns = np.asarray([names.index(name) for name in model_joint_names])
    return {
        "path": path,
        "qpos": qpos,
        "fps": fps,
        "joint_pos_model_order": qpos[:, 7 + source_columns],
    }


def set_frame(model: mujoco.MjModel, data: mujoco.MjData, motion: dict, frame: int,
              root_qpos: int, hinge_qpos: np.ndarray) -> None:
    data.qpos[:] = model.qpos0
    data.qpos[root_qpos:root_qpos + 7] = motion["qpos"][frame, :7]
    data.qpos[hinge_qpos] = motion["joint_pos_model_order"][frame]
    data.qvel[:] = 0.0
    data.time = frame / motion["fps"]
    mujoco.mj_forward(model, data)


def play(model: mujoco.MjModel, motions: list[dict], speed: float, loop: bool) -> None:
    from mujoco import viewer as mujoco_viewer

    data = mujoco.MjData(model)
    model_joint_names, hinge_qpos = joint_qpos_addresses(model)
    del model_joint_names
    root_qpos = free_joint_qpos_address(model)
    root_body = model.jnt_bodyid[
        next(i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE)
    ]
    with mujoco_viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = int(root_body)
        viewer.cam.distance = 2.5
        while viewer.is_running():
            for index, motion in enumerate(motions, start=1):
                print(
                    f"PLAY [{index}/{len(motions)}] {motion['path'].stem}: "
                    f"{len(motion['qpos'])} frames @ {motion['fps']:g} Hz",
                    flush=True,
                )
                deadline = time.monotonic()
                for frame in range(len(motion["qpos"])):
                    if not viewer.is_running():
                        return
                    set_frame(model, data, motion, frame, root_qpos, hinge_qpos)
                    viewer.sync()
                    deadline += 1.0 / (motion["fps"] * speed)
                    time.sleep(max(0.0, deadline - time.monotonic()))
            if not loop:
                return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--motion", action="append", default=[],
                        help="Motion stem to play; repeat for multiple motions. Default: all")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")

    model_path = args.model.expanduser().resolve()
    dataset_root = args.dataset_root.expanduser().resolve()
    model_hash = sha256(model_path)
    model = mujoco.MjModel.from_xml_path(str(model_path))
    knee_ranges = validate_model(model)
    model_joint_names, _ = joint_qpos_addresses(model)
    paths = discover_motions(dataset_root, args.motion)
    motions = [load_motion(path, model_hash, model_joint_names) for path in paths]
    print(f"MODEL {model_path}", flush=True)
    print(f"MODEL_SHA256 {model_hash}", flush=True)
    for name, joint_range in knee_ranges.items():
        print(f"KNEE_RANGE_DEG {name} {joint_range}", flush=True)
    for motion in motions:
        print(
            f"VALID {motion['path'].stem} frames={len(motion['qpos'])} "
            f"fps={motion['fps']:g}",
            flush=True,
        )
    if not args.validate_only:
        play(model, motions, args.speed, args.loop)


if __name__ == "__main__":
    main()
