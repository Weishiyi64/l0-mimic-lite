"""Rebuild AMP references with V5 FK, joint limits and sole support geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "src/assets/robots/luvbotic_l0"
sys.path.insert(0, str(ROOT))
from v5_parameters import L0_LEG_JOINT_NAMES


def capsule_bottom(model, data):
    """Lowest collision point on either four-capsule sole."""
    feet = {model.body(side+"_ankle_roll_link").id for side in ("left", "right")}
    heights = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] not in feet or not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_CAPSULE:
            raise ValueError("This adaptation requires capsule sole geometry")
        axis_z = abs(data.geom_xmat[geom].reshape(3, 3)[2, 2])
        heights.append(data.geom_xpos[geom, 2] - model.geom_size[geom, 0]
                       - model.geom_size[geom, 1] * axis_z)
    if not heights:
        raise ValueError("No sole collision capsules found")
    return float(min(heights))


def set_pose(model, data, frame, joints):
    data.qpos[:3] = frame[:3]
    data.qpos[3:7] = frame[[6,3,4,5]]  # XYZW dataset -> WXYZ MuJoCo
    for index, name in enumerate(L0_LEG_JOINT_NAMES):
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = joints[index]
    mujoco.mj_kinematics(model, data)


def rebuild(source, target, old, new):
    original = json.loads(source.read_text())
    frames = np.asarray(original["Frames"], dtype=np.float64)
    if frames.ndim != 2 or frames.shape[1] not in (51,54) or len(frames) < 2 or not np.isfinite(frames).all():
        raise ValueError(f"Unsupported AMP frames: {source}, {frames.shape}")
    dt = float(original["FrameDuration"])
    if dt <= 0:
        raise ValueError(f"Invalid frame duration in {source}")
    result = frames.copy()
    rotations = Rotation.from_quat(frames[:,3:7])
    root_quats = rotations.as_quat()
    root_quats[root_quats[:,3] < 0] *= -1
    result[:,3:7] = root_quats
    limits = np.array([new.jnt_range[new.joint(name).id] for name in L0_LEG_JOINT_NAMES])
    result[:,7:19] = np.clip(frames[:,7:19], limits[:,0], limits[:,1])
    changed = np.abs(result[:,7:19]-frames[:,7:19]) > 1e-10
    old_data, new_data = mujoco.MjData(old), mujoco.MjData(new)
    hip_ids = {label:[model.body(s+"_hip_pitch_link").id for s in ("left","right")] for label,model in (("old",old),("new",new))}
    sole_heights = []
    for i, frame in enumerate(result):
        set_pose(old, old_data, frames[i], frames[i,7:19])
        set_pose(new, new_data, frame, frame[7:19])
        # Preserve world hip location after the base-frame change. Joint-limit
        # projection and the new sole shape may require a small vertical lift.
        frame[:3] += old_data.xpos[hip_ids["old"]].mean(0)-new_data.xpos[hip_ids["new"]].mean(0)
        set_pose(new, new_data, frame, frame[7:19])
        old_bottom = capsule_bottom(old, old_data)
        frame[2] += max(0.0, old_bottom)-capsule_bottom(new, new_data)
        set_pose(new, new_data, frame, frame[7:19])
        sole_heights.append(capsule_bottom(new, new_data))
        base_rotation = rotations[i]
        for j, side in enumerate(("left","right")):
            body = new.body(side+"_ankle_roll_link").id
            position = base_rotation.inv().apply(new_data.xpos[body]-frame[:3])
            quat = (base_rotation.inv()*Rotation.from_matrix(new_data.xmat[body].reshape(3,3))).as_quat()
            if quat[3] < 0:
                quat *= -1
            frame[19+7*j:26+7*j] = np.r_[position,quat]
    # Same backward finite-difference convention as the original exporter.
    # The first frame uses the next interval because no preceding sample exists.
    velocity_world = np.diff(result[:,:3], axis=0)/dt
    velocity_world = np.vstack((velocity_world[0],velocity_world))
    result[:,33:36] = rotations.inv().apply(velocity_world)
    angular_world = (rotations[1:]*rotations[:-1].inv()).as_rotvec()/dt
    angular_world = np.vstack((angular_world[0],angular_world))
    result[:,36:39] = rotations.inv().apply(angular_world)
    joint_velocity = np.diff(result[:,7:19], axis=0)/dt
    result[:,39:51] = np.vstack((joint_velocity[0],joint_velocity))
    if result.shape[1] == 54:
        result[:,51:54] = rotations.inv().apply(np.tile([0.,0.,-1.],(len(result),1)))
    original["Frames"] = result.tolist()
    original["Retargeting"] = {
        "model": "L0 V5", "source": source.name,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "model_xml_sha256": hashlib.sha256((ROOT/"xmls/l0.xml").read_bytes()).hexdigest(),
        "method": "hip-reference alignment; joint-limit projection; new sole support clearance; FK anchors; recomputed velocities",
    }
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(original,indent=2,ensure_ascii=False)+"\n")
    return {
        "file": source.name, "frames": len(result),
        "source_sha256": original["Retargeting"]["source_sha256"],
        "projected_joint_samples": int(changed.sum()),
        "projection_max_rad": float(np.abs(result[:,7:19]-frames[:,7:19]).max()),
        "projected_samples_by_joint": dict(zip(L0_LEG_JOINT_NAMES,changed.sum(0).astype(int).tolist())),
        "mean_root_z_shift_m": float(np.mean(result[:,2]-frames[:,2])),
        "min_sole_height_m": float(min(sole_heights)),
        "max_root_linear_speed_m_s": float(np.linalg.norm(result[:,33:36],axis=1).max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT/"src/assets/motions/luvbotic_l0/amp_txt")
    args = parser.parse_args()
    if args.source_dir.resolve() == args.output_dir.resolve():
        raise ValueError("Source and V5 output directories must differ")
    old = mujoco.MjModel.from_xml_path(str(args.source_model))
    new = mujoco.MjModel.from_xml_path(str(ROOT/"xmls/l0.xml"))
    files = sorted(args.source_dir.glob("*.txt"))
    if not files:
        raise ValueError("No source AMP files found")
    rows = [rebuild(p, args.output_dir/p.name, old, new) for p in files]
    report = {"source_directory": str(args.source_dir), "source_model": str(args.source_model),
              "output_directory": str(args.output_dir), "files": rows,
              "frame_count": sum(row["frames"] for row in rows),
              "limitations": ["Kinematic retargeting; not a guarantee of dynamic feasibility."]}
    (args.output_dir/"retarget_v5_manifest.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
