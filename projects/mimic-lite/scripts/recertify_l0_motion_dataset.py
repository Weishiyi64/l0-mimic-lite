#!/usr/bin/env python3
"""Recertify an L0 NPZ dataset after compatible MJCF joint-range widening.

The motion arrays are preserved exactly.  Recertification is allowed only when
the source and target XMLs are identical except for widened hinge-joint ranges,
the NPZ names/order match both models, target FK matches source FK for every
frame, and the target introduces no larger joint-limit violation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


RECERTIFICATION_VERSION = "l0_mjcf_range_widening_v1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalized_text(element: ET.Element) -> str:
    return (element.text or "").strip()


def verify_range_widening(source_xml: Path, target_xml: Path) -> list[dict]:
    """Require identical XML except for one or more widened joint ranges."""
    source_root = ET.parse(source_xml).getroot()
    target_root = ET.parse(target_xml).getroot()
    changes: list[dict] = []

    def compare(source: ET.Element, target: ET.Element, location: str) -> None:
        if source.tag != target.tag or _normalized_text(source) != _normalized_text(target):
            raise ValueError(f"MJCF structure/text differs at {location}")
        if len(source) != len(target):
            raise ValueError(f"MJCF child count differs at {location}")
        if set(source.attrib) != set(target.attrib):
            raise ValueError(f"MJCF attributes differ at {location}")
        for key, old_value in source.attrib.items():
            new_value = target.attrib[key]
            if old_value == new_value:
                continue
            if source.tag != "joint" or key != "range":
                raise ValueError(f"MJCF attribute {key!r} differs at {location}")
            old_range = np.fromstring(old_value, sep=" ")
            new_range = np.fromstring(new_value, sep=" ")
            if old_range.shape != (2,) or new_range.shape != (2,):
                raise ValueError(f"Invalid joint range at {location}")
            if new_range[0] > old_range[0] or new_range[1] < old_range[1]:
                raise ValueError(f"Joint range became narrower at {location}")
            changes.append({
                "joint": source.attrib.get("name"),
                "source_range_rad": old_range.tolist(),
                "target_range_rad": new_range.tolist(),
            })
        for index, (old_child, new_child) in enumerate(zip(source, target)):
            name = old_child.attrib.get("name", str(index))
            compare(old_child, new_child, f"{location}/{old_child.tag}[{name}]")

    compare(source_root, target_root, source_root.tag)
    if not changes:
        raise ValueError("Source and target MJCFs have no joint-range widening")
    return changes


def hinge_names(model: mujoco.MjModel) -> list[str]:
    return [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index)
        for index in range(model.njnt)
        if model.jnt_type[index] == mujoco.mjtJoint.mjJNT_HINGE
    ]


def max_limit_violation(model: mujoco.MjModel, names: list[str], joint_pos: np.ndarray) -> float:
    maximum = 0.0
    for column, name in enumerate(names):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        low, high = model.jnt_range[joint_id]
        violation = np.maximum.reduce(
            [low - joint_pos[:, column], joint_pos[:, column] - high,
             np.zeros(len(joint_pos))]
        )
        maximum = max(maximum, float(violation.max()))
    return maximum


def verify_fk(source_model: mujoco.MjModel, target_model: mujoco.MjModel,
              qpos: np.ndarray) -> tuple[float, float]:
    source_data, target_data = mujoco.MjData(source_model), mujoco.MjData(target_model)
    max_position_error = 0.0
    max_quaternion_error = 0.0
    for frame in qpos:
        source_data.qpos[:] = frame
        target_data.qpos[:] = frame
        mujoco.mj_forward(source_model, source_data)
        mujoco.mj_forward(target_model, target_data)
        max_position_error = max(
            max_position_error,
            float(np.max(np.abs(source_data.xpos - target_data.xpos))),
        )
        # q and -q encode the same rotation.
        direct = np.max(np.abs(source_data.xquat - target_data.xquat))
        negated = np.max(np.abs(source_data.xquat + target_data.xquat))
        max_quaternion_error = max(max_quaternion_error, float(min(direct, negated)))
    if max_position_error > 1e-10 or max_quaternion_error > 1e-10:
        raise ValueError(
            "Target model changes motion FK: "
            f"position={max_position_error}, quaternion={max_quaternion_error}"
        )
    return max_position_error, max_quaternion_error


def recertify_motion(path: Path, source_root: Path, output_root: Path,
                     source_model: mujoco.MjModel, target_model: mujoco.MjModel,
                     source_hash: str, target_hash: str, changes: list[dict]) -> dict:
    relative = path.relative_to(source_root)
    output = output_root / relative
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key].copy() for key in loaded.files}
    recorded_hash = str(arrays.get("model_xml_sha256", np.array([""])).item())
    if recorded_hash != source_hash:
        raise ValueError(f"{path}: recorded MJCF hash does not match --source-model")
    names = arrays["joint_names"].tolist()
    if names != hinge_names(source_model) or names != hinge_names(target_model):
        raise ValueError(f"{path}: joint names/order differ from the source or target model")
    qpos, qvel, joint_pos = arrays["qpos"], arrays["qvel"], arrays["joint_pos"]
    if qpos.ndim != 2 or qpos.shape[1] != source_model.nq or qvel.shape != (len(qpos), source_model.nv):
        raise ValueError(f"{path}: invalid qpos/qvel shape")
    if joint_pos.shape != (len(qpos), len(names)) or not np.array_equal(joint_pos, qpos[:, 7:]):
        raise ValueError(f"{path}: joint_pos does not exactly match qpos joint columns")
    if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
        raise ValueError(f"{path}: non-finite motion")
    np.testing.assert_allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1.0, atol=1e-6)
    source_violation = max_limit_violation(source_model, names, joint_pos)
    target_violation = max_limit_violation(target_model, names, joint_pos)
    if target_violation > source_violation + 1e-10:
        raise ValueError(f"{path}: target model introduces a larger joint-limit violation")
    position_error, quaternion_error = verify_fk(source_model, target_model, qpos)

    bvh = path.with_suffix(".bvh")
    if bvh.is_file() and "source_sha256" in arrays:
        if str(arrays["source_sha256"].item()) != sha256(bvh):
            raise ValueError(f"{path}: adjacent BVH does not match recorded source hash")
    arrays["source_model_xml_sha256"] = np.array([source_hash])
    arrays["model_xml_sha256"] = np.array([target_hash])
    arrays["recertification_version"] = np.array([RECERTIFICATION_VERSION])
    np.savez_compressed(output, **arrays)
    with np.load(output, allow_pickle=False) as saved:
        for key, value in arrays.items():
            np.testing.assert_array_equal(saved[key], value)

    report = {
        "motion": str(relative),
        "frames": len(qpos),
        "fps": float(np.asarray(arrays["fps"]).item()),
        "source_npz_sha256": sha256(path),
        "recertified_npz_sha256": sha256(output),
        "source_model_xml_sha256": source_hash,
        "model_xml_sha256": target_hash,
        "recertification_version": RECERTIFICATION_VERSION,
        "allowed_model_changes": changes,
        "source_max_joint_limit_violation_rad": source_violation,
        "target_max_joint_limit_violation_rad": target_violation,
        "max_fk_position_error_m": position_error,
        "max_fk_quaternion_component_error": quaternion_error,
        "motion_arrays_preserved": True,
    }
    report_path = output.parent / "reports" / f"{output.stem}_recertification.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    conversion_report_path = output.parent / "reports" / f"{output.stem}.json"
    if conversion_report_path.is_file():
        conversion_report = json.loads(conversion_report_path.read_text(encoding="utf-8"))
        conversion_report["source_model_xml_sha256"] = source_hash
        conversion_report["model_xml_sha256"] = target_hash
        conversion_report["npz_sha256"] = report["recertified_npz_sha256"]
        conversion_report["recertification_version"] = RECERTIFICATION_VERSION
        conversion_report["recertification_report"] = report_path.name
        conversion_report_path.write_text(
            json.dumps(conversion_report, indent=2) + "\n", encoding="utf-8"
        )

    conversion_summary_path = output.parent / "conversion_summary.json"
    if conversion_summary_path.is_file():
        conversion_summary = json.loads(conversion_summary_path.read_text(encoding="utf-8"))
        conversion_summary["source_model_xml_sha256"] = source_hash
        conversion_summary["model_xml_sha256"] = target_hash
        conversion_summary["recertification_version"] = RECERTIFICATION_VERSION
        for motion in conversion_summary.get("motions", []):
            if motion.get("output") == output.name:
                motion["source_model_xml_sha256"] = source_hash
                motion["model_xml_sha256"] = target_hash
                motion["npz_sha256"] = report["recertified_npz_sha256"]
                motion["recertification_version"] = RECERTIFICATION_VERSION
        conversion_summary_path.write_text(
            json.dumps(conversion_summary, indent=2) + "\n", encoding="utf-8"
        )

    manifest_path = output.parent / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["source_model_xml_sha256"] = source_hash
        manifest["model_xml_sha256"] = target_hash
        manifest["recertification_version"] = RECERTIFICATION_VERSION
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--target-model", type=Path, required=True)
    args = parser.parse_args()
    source_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    source_xml = args.source_model.expanduser().resolve()
    target_xml = args.target_model.expanduser().resolve()
    if output_root.exists():
        raise FileExistsError(f"Output already exists: {output_root}")
    motions = sorted(source_root.glob("*/*.npz"))
    if not motions:
        raise ValueError(f"No one-level nested NPZ motions found under {source_root}")
    source_hash, target_hash = sha256(source_xml), sha256(target_xml)
    changes = verify_range_widening(source_xml, target_xml)
    source_model = mujoco.MjModel.from_xml_path(str(source_xml))
    target_model = mujoco.MjModel.from_xml_path(str(target_xml))
    if (source_model.nq, source_model.nv) != (target_model.nq, target_model.nv):
        raise ValueError("Source and target model state dimensions differ")

    shutil.copytree(source_root, output_root)
    reports = [
        recertify_motion(path, source_root, output_root, source_model, target_model,
                         source_hash, target_hash, changes)
        for path in motions
    ]
    summary = {
        "recertification_version": RECERTIFICATION_VERSION,
        "source_root": str(source_root),
        "source_model": str(source_xml),
        "source_model_xml_sha256": source_hash,
        "target_model": str(target_xml),
        "model_xml_sha256": target_hash,
        "allowed_model_changes": changes,
        "motion_count": len(reports),
        "motions": reports,
    }
    (output_root / "recertification_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (output_root / "recertification_command.txt").write_text(
        " ".join(map(str, [sys.executable, *sys.argv])) + "\n", encoding="utf-8"
    )
    print(f"RECERTIFIED {len(reports)} motions: {output_root}", flush=True)


if __name__ == "__main__":
    main()
